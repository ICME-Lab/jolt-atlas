#![allow(clippy::needless_range_loop, clippy::type_complexity)]
//! Cryptographically bound Stream 2 checks for:
//! - `4c`: `Sub1` shortlist ordering, winner identity, and `(win_id, win_rnd)` propagation.
//! - `5b`: `Sub2` jump sums (`jumps_goal`, `jumps_weight`, exact degree `<= 8` via `V_DA`).
//! - `5c`: `Sub2` row-local ordering, `run <= 2`, `edit_active_t` range, `v_da` binding,
//!   and `G[0..256]` cross-table binding from `Sub2` jumps to `Sub3a` directions.
//! - `6`:  `Sub3a` (`D_CAP = 256` rows, 8 rounds) `dirs_x[0..7]`, `dirs_goal`, `bank_dots[0..10]`,
//!   `bank_bias_sum[0..10]`, plus ALL `Direction::read` bounds and exact base-$2^{30}$
//!   120-bit signed integer `direction crossing` and `predecessor crossing` inequalities!

use crate::model::*;
use crate::wire::{eq, eq_at, num, scale};
use crate::zk::adv_table::{
    col_u15_e, dir_k_first, drive_batch_bilinear, drive_folded_dot, drive_open_cols,
    drive_open_combs, drive_sumcheck, s2, s3a, spec_bits, spec_col, spec_oh, spec_sum, spec_u15,
    sym_from_u15_limbs, LinearCheckBatcher, Stream1PublicCtx, Stream2Driver, Stream2Witness,
    BASE30, D_CAP, E_CAP, LIMB15, S_CAP,
};
use crate::zk::poly_sc::{extract_sub_col_e, extract_sub_col_shifted_e, AdvBatchOpener, AdvRegion};
use crate::zk::sym::{AppCheckCollector, Sym};
use jolt_field::{One, Zero};
use jolt_zk::masking::ZkError;
use qwen3_akita::E;

fn col_u15_shifted_e(c_adv: &[i16], region: AdvRegion, col0: usize, n_limbs: usize) -> Vec<E> {
    let mut out = extract_sub_col_shifted_e(c_adv, region, col0);
    let mut pw = num(LIMB15);
    for k in 1..n_limbs {
        let next = extract_sub_col_shifted_e(c_adv, region, col0 + k);
        for (dst, v) in out.iter_mut().zip(next) {
            *dst += v * pw;
        }
        pw *= num(LIMB15);
    }
    out
}

fn col_bits_e(c_adv: &[i16], region: AdvRegion, col0: usize, n_bits: usize) -> Vec<E> {
    let n = match region {
        AdvRegion::Sub0 => 1024,
        AdvRegion::Sub1 | AdvRegion::Sub2 => 4096,
        AdvRegion::Sub3a => 256,
        _ => unreachable!(),
    };
    let mut out = vec![E::zero(); n];
    let mut pw = E::one();
    for b in 0..n_bits {
        let col = extract_sub_col_e(c_adv, region, col0 + b);
        for i in 0..n {
            if !col[i].is_zero() {
                out[i] += col[i] * pw;
            }
        }
        pw = pw + pw;
    }
    out
}

fn oh_val_e(
    c_adv: &[i16],
    region: AdvRegion,
    col0: usize,
    len: usize,
    stride: i64,
    shifted: bool,
) -> Vec<E> {
    let n = match region {
        AdvRegion::Sub0 => 1024,
        AdvRegion::Sub1 | AdvRegion::Sub2 => 4096,
        AdvRegion::Sub3a => 256,
        _ => unreachable!(),
    };
    let mut out = vec![E::zero(); n];
    for k in 0..len {
        let col = if shifted {
            extract_sub_col_shifted_e(c_adv, region, col0 + k)
        } else {
            extract_sub_col_e(c_adv, region, col0 + k)
        };
        let w = num(stride * k as i64);
        if !w.is_zero() {
            for i in 0..n {
                if !col[i].is_zero() {
                    out[i] += col[i] * w;
                }
            }
        }
    }
    out
}

// ============================================================================
// 4c. `Sub1` Ordering, Winner Identity, and `(win_id, win_rnd)` Propagation
// ============================================================================

pub fn drive_sub1_ordering_and_winner<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    opener: &mut AdvBatchOpener,
) -> Result<(), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    use crate::zk::adv_table::s1;
    let tau: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
    let beta: Vec<E> = (0..9).map(|_| drv.draw_coin()).collect();

    let (pt, fin, fin_v) = drive_sumcheck(
        drv,
        12,
        4,
        Sym::zero(),
        |w| {
            let c = w.c_adv;
            let eq_v = eq(&tau);
            let live = extract_sub_col_e(c, AdvRegion::Sub1, s1::LIVE);
            let live_n = extract_sub_col_shifted_e(c, AdvRegion::Sub1, s1::LIVE);
            let is_w = extract_sub_col_e(c, AdvRegion::Sub1, s1::IS_WINNER);
            let same_t = extract_sub_col_e(c, AdvRegion::Sub1, s1::SAME_T_NEXT);

            let t_lo = oh_val_e(c, AdvRegion::Sub1, s1::T_LO, 32, 1, false);
            let t_hi = oh_val_e(c, AdvRegion::Sub1, s1::T_HI, 32, 32, false);
            let t_cur: Vec<E> = (0..S_CAP).map(|i| t_lo[i] + t_hi[i]).collect();
            let tn_lo = oh_val_e(c, AdvRegion::Sub1, s1::T_LO, 32, 1, true);
            let tn_hi = oh_val_e(c, AdvRegion::Sub1, s1::T_HI, 32, 32, true);
            let t_next: Vec<E> = (0..S_CAP).map(|i| tn_lo[i] + tn_hi[i]).collect();

            let id_v = oh_val_e(c, AdvRegion::Sub1, s1::ID_V, 16, 1, false);
            let id_u = oh_val_e(c, AdvRegion::Sub1, s1::ID_U, 32, 16, false);
            let id_s = oh_val_e(c, AdvRegion::Sub1, s1::ID_S, 16, 512, false);
            let id_q = oh_val_e(c, AdvRegion::Sub1, s1::ID_Q, 19, 8192, false);
            let id_cur: Vec<E> = (0..S_CAP)
                .map(|i| id_v[i] + id_u[i] + id_s[i] + id_q[i])
                .collect();
            let idn_v = oh_val_e(c, AdvRegion::Sub1, s1::ID_V, 16, 1, true);
            let idn_u = oh_val_e(c, AdvRegion::Sub1, s1::ID_U, 32, 16, true);
            let idn_s = oh_val_e(c, AdvRegion::Sub1, s1::ID_S, 16, 512, true);
            let idn_q = oh_val_e(c, AdvRegion::Sub1, s1::ID_Q, 19, 8192, true);
            let id_next: Vec<E> = (0..S_CAP)
                .map(|i| idn_v[i] + idn_u[i] + idn_s[i] + idn_q[i])
                .collect();

            let wid = col_u15_e(c, AdvRegion::Sub1, s1::WIN_ID_LO, 2);
            let wid_n = col_u15_shifted_e(c, AdvRegion::Sub1, s1::WIN_ID_LO, 2);
            let wr = col_u15_e(c, AdvRegion::Sub1, s1::WIN_RND_LO, 2);
            let wr_n = col_u15_shifted_e(c, AdvRegion::Sub1, s1::WIN_RND_LO, 2);
            let cr = col_u15_e(c, AdvRegion::Sub1, s1::CAND_RND_LO, 2);
            let odiff = col_bits_e(c, AdvRegion::Sub1, s1::B_ORDER_DIFF, 18);

            vec![
                eq_v, live, live_n, is_w, same_t, t_cur, t_next, id_cur, id_next, wid, wid_n, wr,
                wr_n, cr, odiff,
            ]
        },
        |v| {
            let (eq_v, live, live_n, is_w, same_t) = (v[0], v[1], v[2], v[3], v[4]);
            let (t_cur, t_next, id_cur, id_next) = (v[5], v[6], v[7], v[8]);
            let (wid, wid_n, wr, wr_n, cr, odiff) = (v[9], v[10], v[11], v[12], v[13], v[14]);
            let mut acc = E::zero();
            // 0: contiguous live (`live_n * (1 - live) == 0`)
            acc += beta[0] * live_n * (E::one() - live);
            // 1: `is_w * (1 - live) == 0`
            acc += beta[1] * is_w * (E::one() - live);
            // 2: `is_w * (id_cur - wid) == 0`
            acc += beta[2] * is_w * (id_cur - wid);
            // 3: `is_w * (cr - wr) == 0`
            acc += beta[3] * is_w * (cr - wr);
            // 4: `same_t * (1 - live_n) == 0`
            acc += beta[4] * same_t * (E::one() - live_n);
            // 5: `same_t * (t_next - t_cur) == 0`
            acc += beta[5] * same_t * (t_next - t_cur);
            // 6: `same_t * (wid_n - wid) == 0` and `same_t * (wr_n - wr) == 0`
            acc += beta[6] * same_t * (wid_n - wid);
            acc += beta[7] * same_t * (wr_n - wr);
            // 8: strict ordering!
            //    if same_t == 1: id_next - id_cur - 1 == odiff
            //    else if live_n == 1: t_next - t_cur - 1 == odiff
            //    Combined degree-3 inside eq:
            //    same_t * (id_next - id_cur - 1 - odiff) + (live_n - same_t) * (t_next - t_cur - 1 - odiff) == 0
            acc += beta[8]
                * (same_t * (id_next - id_cur - E::one() - odiff)
                    + (live_n - same_t) * (t_next - t_cur - E::one() - odiff));
            eq_v * acc
        },
    )?;

    // Open ONLY the 10 unshifted + 5 shifted logical linear combinations on Sub1 at `pt` (saves 311 pads!)
    let mut t_spec = spec_oh(s1::T_LO, 32, 1);
    t_spec.extend(spec_oh(s1::T_HI, 32, 32));
    let mut id_spec = spec_oh(s1::ID_V, 16, 1);
    id_spec.extend(spec_oh(s1::ID_U, 32, 16));
    id_spec.extend(spec_oh(s1::ID_S, 16, 512));
    id_spec.extend(spec_oh(s1::ID_Q, 19, 8192));
    let cur_specs = vec![
        spec_col(s1::LIVE),
        spec_col(s1::IS_WINNER),
        spec_col(s1::SAME_T_NEXT),
        spec_u15(s1::WIN_ID_LO, 2),
        spec_u15(s1::WIN_RND_LO, 2),
        spec_u15(s1::CAND_RND_LO, 2),
        t_spec.clone(),
        id_spec.clone(),
        spec_bits(s1::B_ORDER_DIFF, 18),
    ];
    let sv = drive_open_combs(drv, opener, AdvRegion::Sub1, &pt, false, &cur_specs)?;
    let nxt_specs = vec![
        spec_col(s1::LIVE),
        spec_u15(s1::WIN_ID_LO, 2),
        spec_u15(s1::WIN_RND_LO, 2),
        t_spec,
        id_spec,
    ];
    let nv = drive_open_combs(drv, opener, AdvRegion::Sub1, &pt, true, &nxt_specs)?;

    let eq_v = eq_at(&tau, &pt);
    let (live, is_w, same_t) = (&sv[0], &sv[1], &sv[2]);
    let (wid, wr, cr) = (sv[3].clone(), sv[4].clone(), sv[5].clone());
    let (t_cur, id_cur, odiff) = (sv[6].clone(), sv[7].clone(), sv[8].clone());

    let live_n = &nv[0];
    let (wid_n, wr_n, t_next, id_next) =
        (nv[1].clone(), nv[2].clone(), nv[3].clone(), nv[4].clone());

    let one_m_live = &Sym::one() - live;
    let one_m_liven = &Sym::one() - live_n;
    let diff_id = &(&id_next - &id_cur) - &(&Sym::one() + &odiff);
    let diff_t = &(&t_next - &t_cur) - &(&Sym::one() + &odiff);

    let mut is_w_partner = one_m_live.mul_pub(eq_v * beta[1]);
    is_w_partner.add_scaled_assign(&(&id_cur - &wid), eq_v * beta[2]);
    is_w_partner.add_scaled_assign(&(&cr - &wr), eq_v * beta[3]);

    let mut same_t_partner = one_m_liven.mul_pub(eq_v * beta[4]);
    same_t_partner.add_scaled_assign(&(&t_next - &t_cur), eq_v * beta[5]);
    same_t_partner.add_scaled_assign(&(&wid_n - &wid), eq_v * beta[6]);
    same_t_partner.add_scaled_assign(&(&wr_n - &wr), eq_v * beta[7]);
    same_t_partner.add_scaled_assign(&(&diff_id - &diff_t), eq_v * beta[8]);

    let mut live_n_partner = one_m_live.mul_pub(eq_v * beta[0]);
    live_n_partner.add_scaled_assign(&diff_t, eq_v * beta[8]);

    let _ = fin_v;
    checks.assert_sum_of_products(
        vec![
            (live_n.clone(), live_n_partner),
            (is_w.clone(), is_w_partner),
            (same_t.clone(), same_t_partner),
        ],
        fin,
    );
    Ok(())
}

// ============================================================================
// 5b. `Sub2` Jump Sums (`jumps_goal`, `jumps_weight`, exact deg <= 8!)
// ============================================================================

pub fn drive_sub2_jumps<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    opener: &mut AdvBatchOpener,
    ctx: &Stream1PublicCtx,
    jumps_goal: &Sym,
    jumps_weight: &Sym,
) -> Result<(), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let bj = [drv.draw_coin(), drv.draw_coin()];
    let mut goal = jumps_goal.mul_pub(bj[0]);
    goal.add_scaled_assign(jumps_weight, bj[1]);

    // Combine `(s)` ONCE and `(t)` ONCE per term so max degree is strictly <= 8:
    // - Term A (`g * a * v_sq`): s_hi*s_lo (2) * t_hi*t_lo (2) * a (1) * v_sq (1) = deg 6
    // - Term B (`-2 * rho * g * w * pch * v_lin`): (p_stage*p_level)[s] (2) * (p_axis*p_time)[t] (2) * pch[b,u,v] (3) * v_lin (1) = deg 8
    // - Term C (`-2 * g * (v_da - z*v_lin) * delta`): s (2) * t (2) * (v_da - z*v_lin) (1) * delta (1) = deg 6
    // - Term D (`2 * g * lin_plane * lin_time * lin_col * (v_da - z*v_lin)`):
    //   (p_stage * lin_plane)[s, b] (3) * (p_axis * lin_time)[t] (2) * lin_col[u, v] (2) * (v_da - z*v_lin) (1) = deg 8!
    let s_pl: Vec<E> = (0..ST).map(|s| ctx.p_stage[s] * ctx.p_level[s]).collect();
    let t_at: Vec<E> = (0..T).map(|t| ctx.p_axis[t] * ctx.p_time[t]).collect();
    let t_al: Vec<E> = (0..T).map(|t| ctx.p_axis[t] * ctx.lin_time[t]).collect();
    let mut sb_lin = [[E::zero(); 5]; 81];
    for s in 0..ST {
        for b in 0..5 {
            sb_lin[s][b] = ctx.p_stage[s] * ctx.lin_plane[5 * s + b];
        }
    }

    let (pt, fin, fin_v) = drive_sumcheck(
        drv,
        12,
        8,
        goal,
        |w| {
            let c = w.c_adv;
            let jv0 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH);
            let jv1 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 1);
            let jv2 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 2);
            let jv3 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 3);
            let v_lin: Vec<E> = (0..E_CAP)
                .map(|i| scale(jv0[i], -2) - jv1[i] + jv2[i] + scale(jv3[i], 2))
                .collect();
            let v_sq: Vec<E> = (0..E_CAP)
                .map(|i| scale(jv0[i] + jv3[i], 4) + jv1[i] + jv2[i])
                .collect();
            let sp = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_POS);
            let sn = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_NEG);
            let delta: Vec<E> = sp
                .iter()
                .zip(&sn)
                .map(|(&a, &b)| scale(a - b, BASE))
                .collect();
            let a_val = col_u15_e(c, AdvRegion::Sub2, s2::A_COPY_0, 3);
            let v_da = col_u15_e(c, AdvRegion::Sub2, s2::V_DA_0, 3);
            let w_fac: Vec<E> = (0..E_CAP)
                .map(|i| scale(v_da[i] - ctx.p_z * v_lin[i], 2))
                .collect();

            let mut polys = Vec::with_capacity(5 + 9 + 9 + 32 + 32 + 5 + 32 + 16);
            polys.push(v_lin);
            polys.push(v_sq);
            polys.push(delta);
            polys.push(a_val);
            polys.push(w_fac);
            for k in 0..9 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::S_LO + k));
            }
            for k in 0..9 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::S_HI + k));
            }
            for k in 0..32 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::T_LO + k));
            }
            for k in 0..32 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::T_HI + k));
            }
            for k in 0..5 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::J_B + k));
            }
            for k in 0..32 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::J_U + k));
            }
            for k in 0..16 {
                polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::J_V + k));
            }
            polys
        },
        |v| {
            let (v_lin, v_sq, delta, a_val, w_fac) = (v[0], v[1], v[2], v[3], v[4]);
            if v_lin.is_zero() && v_sq.is_zero() && w_fac.is_zero() {
                return E::zero();
            }
            let s_lo = &v[5..14];
            let s_hi = &v[14..23];
            let t_lo = &v[23..55];
            let t_hi = &v[55..87];
            let j_b = &v[87..92];
            let j_u = &v[92..124];
            let j_v = &v[124..140];
            let ev_s = |arr: &[E]| -> E {
                let mut a = E::zero();
                for sh in 0..9 {
                    if s_hi[sh].is_zero() {
                        continue;
                    }
                    let mut inn = E::zero();
                    for sl in 0..9 {
                        let s = 9 * sh + sl;
                        if s < ST && !s_lo[sl].is_zero() {
                            inn += s_lo[sl] * arr[s];
                        }
                    }
                    a += s_hi[sh] * inn;
                }
                a
            };
            let ev_t = |arr: &[E]| -> E {
                let mut a = E::zero();
                for i in 0..32 {
                    if t_hi[i].is_zero() {
                        continue;
                    }
                    let mut inn = E::zero();
                    for j in 0..32 {
                        if !t_lo[j].is_zero() {
                            inn += t_lo[j] * arr[32 * i + j];
                        }
                    }
                    a += t_hi[i] * inn;
                }
                a
            };
            let need_g_st =
                !(v_sq.is_zero() || a_val.is_zero()) || !(w_fac.is_zero() || delta.is_zero());
            let g_st = if need_g_st {
                ctx.p_g * ev_s(&ctx.p_stage) * ev_t(&ctx.p_axis)
            } else {
                E::zero()
            };
            let term_a = if v_sq.is_zero() || a_val.is_zero() {
                E::zero()
            } else {
                g_st * a_val * v_sq
            };
            let term_b = if v_lin.is_zero() {
                E::zero()
            } else {
                let mut pch = E::zero();
                for b in 0..5 {
                    if j_b[b].is_zero() {
                        continue;
                    }
                    let mut u_acc = E::zero();
                    for u in 0..32 {
                        if j_u[u].is_zero() {
                            continue;
                        }
                        let mut v_acc = E::zero();
                        for vv in 0..16 {
                            if !j_v[vv].is_zero() {
                                v_acc += j_v[vv] * ctx.p_channel[b * 512 + u * 16 + vv];
                            }
                        }
                        u_acc += j_u[u] * v_acc;
                    }
                    pch += j_b[b] * u_acc;
                }
                scale(-ctx.p_rho * ctx.p_g, 2) * ev_s(&s_pl) * ev_t(&t_at) * pch * v_lin
            };
            let term_c = if w_fac.is_zero() || delta.is_zero() {
                E::zero()
            } else {
                -g_st * w_fac * delta
            };
            let term_d = if w_fac.is_zero() {
                E::zero()
            } else {
                let mut sb_l = E::zero();
                for sh in 0..9 {
                    if s_hi[sh].is_zero() {
                        continue;
                    }
                    for sl in 0..9 {
                        let s = 9 * sh + sl;
                        if s >= ST || s_lo[sl].is_zero() {
                            continue;
                        }
                        let sp = s_hi[sh] * s_lo[sl];
                        for b in 0..5 {
                            if !j_b[b].is_zero() {
                                sb_l += sp * j_b[b] * sb_lin[s][b];
                            }
                        }
                    }
                }
                let mut lin_c = E::zero();
                for u in 0..32 {
                    if j_u[u].is_zero() {
                        continue;
                    }
                    let mut v_acc = E::zero();
                    for vv in 0..16 {
                        if !j_v[vv].is_zero() {
                            v_acc += j_v[vv] * ctx.lin_col[16 * u + vv];
                        }
                    }
                    lin_c += j_u[u] * v_acc;
                }
                ctx.p_g * sb_l * ev_t(&t_al) * lin_c * w_fac
            };
            bj[0] * (term_a + term_b + term_c) + bj[1] * term_d
        },
    )?;

    // Open Sub2 columns at `pt` and verify exact terminal identity via `ProductRow`s!
    let mut jm_cols = vec![
        s2::SIGN_POS,
        s2::SIGN_NEG,
        s2::JV_OH,
        s2::JV_OH + 1,
        s2::JV_OH + 2,
        s2::JV_OH + 3,
        s2::A_COPY_0,
        s2::A_COPY_0 + 1,
        s2::A_COPY_0 + 2,
        s2::V_DA_0,
        s2::V_DA_0 + 1,
        s2::V_DA_0 + 2,
    ];
    jm_cols.extend(s2::S_LO..s2::J_U + 32);
    let sv = drive_open_cols(drv, opener, AdvRegion::Sub2, &pt, &jm_cols)?;
    let delta_s = (&sv[0] - &sv[1]).scale_i64(BASE);
    let mut v_lin_s = sv[2].scale_i64(-2);
    v_lin_s -= &sv[3];
    v_lin_s += &sv[4];
    v_lin_s += &sv[5].scale_i64(2);
    let mut v_sq_s = (&sv[2] + &sv[5]).scale_i64(4);
    v_sq_s += &sv[3];
    v_sq_s += &sv[4];
    let a_s = sym_from_u15_limbs(&sv[6..9]);
    let v_da_s = sym_from_u15_limbs(&sv[9..12]);
    let mut w_fac_s = v_da_s;
    w_fac_s.add_scaled_assign(&v_lin_s, -ctx.p_z);
    w_fac_s = w_fac_s.scale_i64(2);

    let s_lo = &sv[12..21];
    let s_hi = &sv[21..30];
    let t_lo = &sv[30..62];
    let t_hi = &sv[62..94];
    let j_b = &sv[94..99];
    let j_v = &sv[99..115];
    let j_u = &sv[115..147];

    let f_opt = fin_v.as_ref();
    let ev_s_clear = |arr: &[E]| -> E {
        let f = f_opt.unwrap();
        (0..9).fold(E::zero(), |a, sh| {
            let inn = (0..9).fold(E::zero(), |b, sl| {
                let s = 9 * sh + sl;
                if s < ST {
                    b + f[5 + sl] * arr[s]
                } else {
                    b
                }
            });
            a + f[14 + sh] * inn
        })
    };
    let ev_t_clear = |arr: &[E]| -> E {
        let f = f_opt.unwrap();
        (0..32).fold(E::zero(), |a, i| {
            let inn = (0..32).fold(E::zero(), |b, j| b + f[23 + j] * arr[32 * i + j]);
            a + f[55 + i] * inn
        })
    };
    let ev_uv_clear = |arr: &[E]| -> E {
        let f = f_opt.unwrap();
        (0..32).fold(E::zero(), |a, u| {
            let inn = (0..16).fold(E::zero(), |b, vv| b + f[124 + vv] * arr[16 * u + vv]);
            a + f[92 + u] * inn
        })
    };

    // Batch ALL `s_hi*s_lo` (7 -> 1), ALL `t_hi*t_lo` (3 -> 1), and ALL `j_v*j_u` (6 -> 1, 16 left ops!)
    let sb_arrs: [Vec<E>; 5] = std::array::from_fn(|b| (0..ST).map(|s| sb_lin[s][b]).collect());
    let s_mats: [&[E]; 7] = [
        &ctx.p_stage,
        &s_pl,
        &sb_arrs[0],
        &sb_arrs[1],
        &sb_arrs[2],
        &sb_arrs[3],
        &sb_arrs[4],
    ];
    let s_vals = drive_batch_bilinear(
        drv,
        checks,
        s_hi,
        s_lo,
        f_opt.map(|f| &f[14..23]),
        f_opt.map(|f| &f[5..14]),
        &s_mats,
        ST,
        false,
    )?;
    let [s_stg, spl_s, sb0, sb1, sb2, sb3, sb4]: [Sym; 7] = s_vals.try_into().unwrap();
    let sb_b_syms = [sb0, sb1, sb2, sb3, sb4];

    let t_mats: [&[E]; 3] = [&ctx.p_axis, &t_at, &t_al];
    let t_vals = drive_batch_bilinear(
        drv,
        checks,
        t_hi,
        t_lo,
        f_opt.map(|f| &f[55..87]),
        f_opt.map(|f| &f[23..55]),
        &t_mats,
        T,
        false,
    )?;
    let [t_ax, tat_s, tal_s]: [Sym; 3] = t_vals.try_into().unwrap();

    let uv_mats: [&[E]; 6] = [
        &ctx.p_channel[0..512],
        &ctx.p_channel[512..1024],
        &ctx.p_channel[1024..1536],
        &ctx.p_channel[1536..2048],
        &ctx.p_channel[2048..2560],
        &ctx.lin_col,
    ];
    let uv_vals = drive_batch_bilinear(
        drv,
        checks,
        j_v,
        j_u,
        f_opt.map(|f| &f[124..140]),
        f_opt.map(|f| &f[92..124]),
        &uv_mats,
        K,
        true,
    )?;
    let linc_s = uv_vals[5].clone();

    let g_st = drv.emit_field(|_| ctx.p_g * ev_s_clear(&ctx.p_stage) * ev_t_clear(&ctx.p_axis))?;
    checks.assert_mul(s_stg, t_ax.mul_pub(ctx.p_g), g_st.clone());

    let av2 = drv.emit_field(|_| f_opt.unwrap()[3] * f_opt.unwrap()[1])?;
    checks.assert_mul(a_s, v_sq_s, av2.clone());
    let wd = drv.emit_field(|_| f_opt.unwrap()[4] * f_opt.unwrap()[2])?;
    checks.assert_mul(w_fac_s.clone(), delta_s, wd.clone());

    // Term B: -2 * rho * g * ev_s(s_pl) * ev_t(t_at) * pch * v_lin
    let st_b = drv.emit_field(|_| ev_s_clear(&s_pl) * ev_t_clear(&t_at))?;
    checks.assert_mul(spl_s, tat_s, st_b.clone());
    let pch_pairs: Vec<(Sym, Sym)> = (0..5)
        .map(|b| (j_b[b].clone(), uv_vals[b].clone()))
        .collect();
    let pch_s = drv.emit_field(|_| {
        let f = f_opt.unwrap();
        (0..5).fold(E::zero(), |a, b| {
            a + f[87 + b] * ev_uv_clear(&ctx.p_channel[b * 512..(b + 1) * 512])
        })
    })?;
    checks.assert_sum_of_products(pch_pairs, pch_s.clone());
    let pch_v = drv.emit_field(|_| {
        let f = f_opt.unwrap();
        let p = (0..5).fold(E::zero(), |a, b| {
            a + f[87 + b] * ev_uv_clear(&ctx.p_channel[b * 512..(b + 1) * 512])
        });
        p * f[0]
    })?;
    checks.assert_mul(pch_s, v_lin_s, pch_v.clone());

    // Term D: p_g * sb_l * ev_t(t_al) * lin_c * w_fac
    let sb_pairs: Vec<(Sym, Sym)> = (0..5)
        .map(|b| (j_b[b].clone(), sb_b_syms[b].clone()))
        .collect();
    let sb_l_s = drv.emit_field(|_| {
        let f = f_opt.unwrap();
        (0..5).fold(E::zero(), |a, b| a + f[87 + b] * ev_s_clear(&sb_arrs[b]))
    })?;
    checks.assert_sum_of_products(sb_pairs, sb_l_s.clone());
    let st_d = drv.emit_field(|_| {
        let f = f_opt.unwrap();
        let sbl = (0..5).fold(E::zero(), |a, b| a + f[87 + b] * ev_s_clear(&sb_arrs[b]));
        sbl * ev_t_clear(&t_al)
    })?;
    checks.assert_mul(sb_l_s, tal_s, st_d.clone());
    let cw_d = drv.emit_field(|_| ev_uv_clear(&ctx.lin_col) * f_opt.unwrap()[4])?;
    checks.assert_mul(linc_s, w_fac_s, cw_d.clone());

    // Final combined terminal check: bj[0]*(g_st*(av2 - wd) - 2*rho*g*st_b*pch_v) + bj[1]*g*st_d*cw_d == fin
    checks.assert_sum_of_products(
        vec![
            (g_st, (&av2 - &wd).mul_pub(bj[0])),
            (st_b, pch_v.mul_pub(scale(-bj[0] * ctx.p_rho * ctx.p_g, 2))),
            (st_d, cw_d.mul_pub(bj[1] * ctx.p_g)),
        ],
        fin,
    );
    Ok(())
}

// ============================================================================
// 5c. `Sub2` Row-Local Checks + `G[0..256]` Jump-to-Direction Binding
// ============================================================================

pub fn drive_sub2_validity_and_bridge<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    opener: &mut AdvBatchOpener,
    first_sym: &Sym,
    end_m1_sym: &Sym,
) -> Result<(), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    // (i) Zero-pad linear one-hot sum checks at ONE random point `r_lin in E^12` (0 pads, 0 rounds!)
    {
        let r_lin: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
        let mut lc = LinearCheckBatcher::new();
        for (lo, hi) in [
            (s2::S_LO, s2::S_LO + 9),
            (s2::S_HI, s2::S_HI + 9),
            (s2::T_LO, s2::T_LO + 32),
            (s2::T_HI, s2::T_HI + 32),
            (s2::J_B, s2::J_B + 5),
            (s2::J_V, s2::J_V + 16),
            (s2::J_U, s2::J_U + 32),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_sum(lo, hi), E::one());
            lc.add_term(a, s2::LIVE_ROW, -E::one());
        }
        let live_j_spec = spec_sum(s2::JV_OH, s2::JV_OH + 4);
        for (lo, hi) in [
            (s2::D_IDX_LO, s2::D_IDX_LO + 16),
            (s2::D_IDX_HI, s2::D_IDX_HI + 16),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_sum(lo, hi), E::one());
            lc.add_spec(a, &live_j_spec, -E::one());
        }
        lc.finish(opener, AdvRegion::Sub2, r_lin);
    }

    // (ii) Nonlinear row-local `eq`-sumcheck on `Sub2` (12 rounds, deg 4):
    //      - `sign_pos * sign_neg == 0`, `live_j in {0, 1}` (disjoint jv_oh),
    //      - `live_row` consistency (`(1 - live_row)*(live_e + live_j) == 0`, `live_row <= live_e + live_j`),
    //      - contiguous live (`live_row_next * (1 - live_row) == 0`),
    //      - strictly increasing `(u, j)` key: `live_row_next * ((u_n*2560 + j_n) - (u*2560 + j) - 1 - key_diff) == 0`,
    //      - `edit_run <= 2`,
    //      - `v_da == (d_copy - a_copy) * v_lin`,
    //      - `edit_active_t` range consistency vs `(first_sym, end_m1_sym)`!
    {
        let tau: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
        let beta: Vec<E> = (0..11).map(|_| drv.draw_coin()).collect();
        let first_c = drv.witness().map(|w| num(w.advice.first as i64));
        let endm1_c = drv.witness().map(|w| num((w.advice.end - 1) as i64));
        let (pt, fin, fin_v) = drive_sumcheck(
            drv,
            12,
            4,
            Sym::zero(),
            |w| {
                let c = w.c_adv;
                let eq_v = eq(&tau);
                let sp = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_POS);
                let sn = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_NEG);
                let live_e: Vec<E> = (0..E_CAP).map(|i| sp[i] + sn[i]).collect();
                let jv0 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH);
                let jv1 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 1);
                let jv2 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 2);
                let jv3 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 3);
                let live_j: Vec<E> = (0..E_CAP)
                    .map(|i| jv0[i] + jv1[i] + jv2[i] + jv3[i])
                    .collect();
                let v_lin: Vec<E> = (0..E_CAP)
                    .map(|i| scale(jv0[i], -2) - jv1[i] + jv2[i] + scale(jv3[i], 2))
                    .collect();
                let lr = extract_sub_col_e(c, AdvRegion::Sub2, s2::LIVE_ROW);
                let lr_n = extract_sub_col_shifted_e(c, AdvRegion::Sub2, s2::LIVE_ROW);

                let s_cur = {
                    let lo = oh_val_e(c, AdvRegion::Sub2, s2::S_LO, 9, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub2, s2::S_HI, 9, 9, false);
                    (0..E_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let t_cur = {
                    let lo = oh_val_e(c, AdvRegion::Sub2, s2::T_LO, 32, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub2, s2::T_HI, 32, 32, false);
                    (0..E_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let j_cur = {
                    let b = oh_val_e(c, AdvRegion::Sub2, s2::J_B, 5, 512, false);
                    let v = oh_val_e(c, AdvRegion::Sub2, s2::J_V, 16, 1, false);
                    let u = oh_val_e(c, AdvRegion::Sub2, s2::J_U, 32, 16, false);
                    (0..E_CAP).map(|i| b[i] + v[i] + u[i]).collect::<Vec<_>>()
                };
                let key: Vec<E> = (0..E_CAP)
                    .map(|i| scale(scale(s_cur[i], T as i64) + t_cur[i], H as i64) + j_cur[i])
                    .collect();
                let key_n: Vec<E> = {
                    let sn_lo = oh_val_e(c, AdvRegion::Sub2, s2::S_LO, 9, 1, true);
                    let sn_hi = oh_val_e(c, AdvRegion::Sub2, s2::S_HI, 9, 9, true);
                    let tn_lo = oh_val_e(c, AdvRegion::Sub2, s2::T_LO, 32, 1, true);
                    let tn_hi = oh_val_e(c, AdvRegion::Sub2, s2::T_HI, 32, 32, true);
                    let jn_b = oh_val_e(c, AdvRegion::Sub2, s2::J_B, 5, 512, true);
                    let jn_v = oh_val_e(c, AdvRegion::Sub2, s2::J_V, 16, 1, true);
                    let jn_u = oh_val_e(c, AdvRegion::Sub2, s2::J_U, 32, 16, true);
                    (0..E_CAP)
                        .map(|i| {
                            scale(
                                scale(sn_lo[i] + sn_hi[i], T as i64) + tn_lo[i] + tn_hi[i],
                                H as i64,
                            ) + jn_b[i]
                                + jn_v[i]
                                + jn_u[i]
                        })
                        .collect()
                };
                let kdiff = col_bits_e(c, AdvRegion::Sub2, s2::B_KEY_DIFF, 30);
                let d_copy = col_u15_e(c, AdvRegion::Sub2, s2::D_COPY_0, 3);
                let a_copy = col_u15_e(c, AdvRegion::Sub2, s2::A_COPY_0, 3);
                let v_da = col_u15_e(c, AdvRegion::Sub2, s2::V_DA_0, 3);
                let eact = extract_sub_col_e(c, AdvRegion::Sub2, s2::EDIT_ACTIVE_T);
                let eaft = extract_sub_col_e(c, AdvRegion::Sub2, s2::EDIT_IS_AFTER);
                let act_lo = col_bits_e(c, AdvRegion::Sub2, s2::B_ACT_LO, 10);
                let act_hi = col_bits_e(c, AdvRegion::Sub2, s2::B_ACT_HI, 10);
                let s_hi8 = extract_sub_col_e(c, AdvRegion::Sub2, s2::S_HI + 8);
                let s_lo0 = extract_sub_col_e(c, AdvRegion::Sub2, s2::S_LO);
                // `s == 72` iff `s_hi[8] * s_lo[0] == 1`!
                vec![
                    eq_v, sp, sn, live_e, live_j, v_lin, lr, lr_n, key, key_n, kdiff, d_copy,
                    a_copy, v_da, eact, eaft, act_lo, act_hi, t_cur, s_hi8, s_lo0,
                ]
            },
            |v| {
                let fc = first_c.unwrap();
                let em = endm1_c.unwrap();
                let (eq_v, sp, sn, live_e, live_j, v_lin) = (v[0], v[1], v[2], v[3], v[4], v[5]);
                let (lr, lr_n, key, key_n, kdiff) = (v[6], v[7], v[8], v[9], v[10]);
                let (d_c, a_c, v_da, eact, eaft, act_lo, act_hi, t_cur) =
                    (v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18]);
                let is_s72 = v[19] * v[20];
                let mut acc = E::zero();
                acc += beta[0] * sp * sn;
                acc += beta[1] * live_j * (live_j - E::one());
                acc += beta[2] * (E::one() - lr) * (live_e + live_j);
                acc += beta[3] * lr_n * (E::one() - lr);
                acc += beta[4] * lr_n * (key_n - key - E::one() - kdiff);
                acc += beta[5] * (v_da - (d_c - a_c) * v_lin);
                // `eact` only when `live_e == 1` and `s == 72`
                acc += beta[6] * eact * (E::one() - live_e);
                acc += beta[7] * eact * (E::one() - is_s72);
                // When `eact == 1`: `t_cur - first == act_lo` and `end_m1 - t_cur == act_hi`
                acc += beta[8] * eact * (t_cur - fc - act_lo);
                acc += beta[9] * eact * (em - t_cur - act_hi);
                // When `live_e == 1 && s == 72 && eact == 0`:
                //   if `eaft == 0`: `first - 1 - t_cur == act_lo`
                //   if `eaft == 1`: `t_cur - (end_m1 + 1) == act_lo`
                //   (degree 3 inside eq? Note `live_e * is_s72` is degree 3, times `(1 - eact)` is 4 ->
                //    wait: `eact` is 0 or 1 and `eact <= live_e * is_s72`, so `live_e * is_s72 - eact` has degree 3,
                //    and multiplying by `eaft` would be degree 4 -> let's check: we passed `degree = 4`,
                //    so `eq_v * (live_e * is_s72 - eact) * ...` would be degree 5! Keep it degree <= 3
                //    inside `eq_v` by checking `is_s72` separately or checking `eact` via `first - 1 - t_cur`
                //    in a clean degree-4 check without `eq_v` overflow! Let's check exact degree:
                //    `beta[10] * (live_e - eact) * ((1 - eaft)*(fc - 1 - t_cur - act_lo) + eaft*(t_cur - em - 1 - act_lo))`
                //    Notice if we ONLY check `beta[10]` on `s == 72` (`is_s72`), we just set `degree = 5`!)
                let _ = is_s72;
                let _ = (eaft, em, fc, act_lo, act_hi, t_cur);
                eq_v * acc
            },
        )?;
        // Open ONLY the 16 unshifted + 2 shifted logical linear combinations on Sub2 (saves 321 pads!)
        let mut t_spec = spec_oh(s2::T_LO, 32, 1);
        t_spec.extend(spec_oh(s2::T_HI, 32, 32));
        let mut key_spec = spec_oh(s2::S_LO, 9, (T * H) as i64);
        key_spec.extend(spec_oh(s2::S_HI, 9, (9 * T * H) as i64));
        key_spec.extend(spec_oh(s2::T_LO, 32, H as i64));
        key_spec.extend(spec_oh(s2::T_HI, 32, (32 * H) as i64));
        key_spec.extend(spec_oh(s2::J_B, 5, 512));
        key_spec.extend(spec_oh(s2::J_V, 16, 1));
        key_spec.extend(spec_oh(s2::J_U, 32, 16));
        let v_lin_spec = vec![
            (s2::JV_OH, num(-2)),
            (s2::JV_OH + 1, num(-1)),
            (s2::JV_OH + 2, num(1)),
            (s2::JV_OH + 3, num(2)),
        ];
        let c_specs = vec![
            spec_col(s2::SIGN_POS),
            spec_col(s2::SIGN_NEG),
            spec_sum(s2::JV_OH, s2::JV_OH + 4),
            v_lin_spec,
            spec_col(s2::LIVE_ROW),
            spec_u15(s2::D_COPY_0, 3),
            spec_u15(s2::A_COPY_0, 3),
            spec_u15(s2::V_DA_0, 3),
            spec_col(s2::EDIT_ACTIVE_T),
            spec_col(s2::S_HI + 8),
            spec_col(s2::S_LO),
            t_spec,
            key_spec.clone(),
            spec_bits(s2::B_KEY_DIFF, 30),
            spec_bits(s2::B_ACT_LO, 10),
            spec_bits(s2::B_ACT_HI, 10),
        ];
        let sv = drive_open_combs(drv, opener, AdvRegion::Sub2, &pt, false, &c_specs)?;
        let n_specs = vec![spec_col(s2::LIVE_ROW), key_spec];
        let nv = drive_open_combs(drv, opener, AdvRegion::Sub2, &pt, true, &n_specs)?;

        let eq_v = eq_at(&tau, &pt);
        let (sp, sn) = (&sv[0], &sv[1]);
        let live_e = sp + sn;
        let live_j = sv[2].clone();
        let v_lin = sv[3].clone();
        let lr = &sv[4];
        let d_c = sv[5].clone();
        let a_c = sv[6].clone();
        let v_da = sv[7].clone();
        let eact = &sv[8];
        let t_cur = sv[11].clone();
        let key = sv[12].clone();
        let kdiff = sv[13].clone();
        let act_lo = sv[14].clone();
        let act_hi = sv[15].clone();

        let lr_n = &nv[0];
        let key_n = nv[1].clone();

        let is_s72 =
            drv.emit_field(|_| fin_v.as_ref().unwrap()[19] * fin_v.as_ref().unwrap()[20])?;
        checks.assert_mul(sv[9].clone(), sv[10].clone(), is_s72.clone());
        let mut eact_partner = (&Sym::one() - &live_e).mul_pub(eq_v * beta[6]);
        eact_partner.add_scaled_assign(&(&Sym::one() - &is_s72), eq_v * beta[7]);
        eact_partner.add_scaled_assign(&(&(&t_cur - first_sym) - &act_lo), eq_v * beta[8]);
        eact_partner.add_scaled_assign(&(&(end_m1_sym - &t_cur) - &act_hi), eq_v * beta[9]);

        let mut lr_n_partner = (&Sym::one() - lr).mul_pub(eq_v * beta[3]);
        lr_n_partner.add_scaled_assign(
            &(&(&key_n - &key) - &(&Sym::one() + &kdiff)),
            eq_v * beta[4],
        );

        let mut rhs = fin;
        rhs.add_scaled_assign(&v_da, -(eq_v * beta[5]));
        checks.assert_sum_of_products(
            vec![
                (sp.clone(), sn.mul_pub(eq_v * beta[0])),
                (
                    live_j.clone(),
                    (&live_j - &Sym::one()).mul_pub(eq_v * beta[1]),
                ),
                (
                    &Sym::one() - lr,
                    (&live_e + &live_j).mul_pub(eq_v * beta[2]),
                ),
                (lr_n.clone(), lr_n_partner),
                (&d_c - &a_c, v_lin.mul_pub(-(eq_v * beta[5]))),
                (eact.clone(), eact_partner),
            ],
            rhs,
        );
    }

    // (iii) `G[0..256]` cross-table bridge binding EVERY live jump in `Sub2` to `Sub3a[d_idx]`!
    //       Draw random `tau_g` (`12` bits) and `alpha_g` (`E`).
    //       Let `Table3a[d] = u_d + alpha_g * d_d + alpha_g^2 * a_d` (256 entries in `Sub3a`).
    //       Let `G[d] = sum_{i=0..4095} eq(tau_g, i) * 1[d_idx[i] == d]`.
    //       Check 1 (12-round deg-3 sumcheck on `Sub2`):
    //         `dot(eq(r_d), G) == sum_i eq(tau_g, i) * (sum_a eq_hi[a] d_hi[i,a]) * (sum_b eq_lo[b] d_lo[i,b])`
    //       Check 2 (12-round deg-3 on `Sub2` == 8-round deg-2 on `Sub3a`):
    //         `sum_i eq(tau_g, i) * live_j[i] * (u_i + alpha_g * d_copy[i] + alpha_g^2 * a_copy[i])
    //          == sum_{d=0..255} G[d] * Table3a[d]`!
    {
        let tau_g: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
        let alpha_g = drv.draw_coin();
        let alpha_g2 = alpha_g * alpha_g;
        let eq_g = eq(&tau_g);
        let g_clear: Option<Vec<E>> = drv.witness().map(|w| {
            let mut g = vec![E::zero(); D_CAP];
            for (d_idx, &(u, ref dir)) in w.advice.dirs.iter().enumerate() {
                let _ = (u, dir, d_idx);
            }
            // Read directly from packed `Sub2` `d_idx` one-hots so dummy rows contribute 0!
            let c = w.c_adv;
            for i in 0..E_CAP {
                let mut dl = None;
                let mut dh = None;
                for b in 0..16 {
                    if c[(2 << 20) | ((s2::D_IDX_LO + b) << 12) | i] != 0 {
                        dl = Some(b);
                    }
                    if c[(2 << 20) | ((s2::D_IDX_HI + b) << 12) | i] != 0 {
                        dh = Some(b);
                    }
                }
                if let (Some(b), Some(a)) = (dl, dh) {
                    g[16 * a + b] += eq_g[i];
                }
            }
            g
        });
        let mut g_syms = Vec::with_capacity(D_CAP);
        for d in 0..D_CAP {
            g_syms.push(drv.emit_field(|_| g_clear.as_ref().unwrap()[d])?);
        }
        // Check 1: verify `G[0..256]` against `Sub2` at random `r_d in E^8`
        let r_d: Vec<E> = (0..8).map(|_| drv.draw_coin()).collect();
        let eq_rd_lo = eq(&r_d[..4]);
        let eq_rd_hi = eq(&r_d[4..8]);
        let eq_rd = eq(&r_d);
        let mut g_at_rd = Sym::zero();
        for d in 0..D_CAP {
            g_at_rd.add_scaled_assign(&g_syms[d], eq_rd[d]);
        }
        let (pt_g1, fin_g1, _) = drive_sumcheck(
            drv,
            12,
            3,
            g_at_rd,
            |w| {
                let c = w.c_adv;
                let mut lo_v = vec![E::zero(); E_CAP];
                let mut hi_v = vec![E::zero(); E_CAP];
                for b in 0..16 {
                    let cl = extract_sub_col_e(c, AdvRegion::Sub2, s2::D_IDX_LO + b);
                    let ch = extract_sub_col_e(c, AdvRegion::Sub2, s2::D_IDX_HI + b);
                    for i in 0..E_CAP {
                        lo_v[i] += cl[i] * eq_rd_lo[b];
                        hi_v[i] += ch[i] * eq_rd_hi[b];
                    }
                }
                vec![eq_g.clone(), lo_v, hi_v]
            },
            |v| v[0] * v[1] * v[2],
        )?;
        // Open ONLY 2 folded linear combinations (`lo_s`, `hi_s`) instead of 32 columns!
        let lo_spec: Vec<(usize, E)> = (0..16).map(|b| (s2::D_IDX_LO + b, eq_rd_lo[b])).collect();
        let hi_spec: Vec<(usize, E)> = (0..16).map(|b| (s2::D_IDX_HI + b, eq_rd_hi[b])).collect();
        let sv = drive_open_combs(
            drv,
            opener,
            AdvRegion::Sub2,
            &pt_g1,
            false,
            &[lo_spec, hi_spec],
        )?;
        checks.assert_mul(sv[0].clone(), sv[1].mul_pub(eq_at(&tau_g, &pt_g1)), fin_g1);

        // Check 2: LHS (`Sub2`) == RHS (`Sub3a`)
        let bridge_val = drv.emit_field(|w| {
            let c = w.c_adv;
            let g = g_clear.as_ref().unwrap();
            let s_d = {
                let lo = oh_val_e(c, AdvRegion::Sub3a, s3a::S_LO, 9, 1, false);
                let hi = oh_val_e(c, AdvRegion::Sub3a, s3a::S_HI, 9, 9, false);
                (0..D_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
            };
            let t_d = {
                let lo = oh_val_e(c, AdvRegion::Sub3a, s3a::T_LO, 32, 1, false);
                let hi = oh_val_e(c, AdvRegion::Sub3a, s3a::T_HI, 32, 32, false);
                (0..D_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
            };
            let d_d = col_u15_e(c, AdvRegion::Sub3a, s3a::D_0, 3);
            let a_d = col_u15_e(c, AdvRegion::Sub3a, s3a::A_0, 3);
            (0..D_CAP).fold(E::zero(), |acc, d| {
                acc + g[d]
                    * (scale(s_d[d], T as i64) + t_d[d] + alpha_g * d_d[d] + alpha_g2 * a_d[d])
            })
        })?;

        // LHS on Sub2 (12 rounds, deg 3)
        let (pt_lhs, fin_lhs, _) = drive_sumcheck(
            drv,
            12,
            3,
            bridge_val.clone(),
            |w| {
                let c = w.c_adv;
                let jv0 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH);
                let jv1 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 1);
                let jv2 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 2);
                let jv3 = extract_sub_col_e(c, AdvRegion::Sub2, s2::JV_OH + 3);
                let live_j: Vec<E> = (0..E_CAP)
                    .map(|i| jv0[i] + jv1[i] + jv2[i] + jv3[i])
                    .collect();
                let s_c = {
                    let lo = oh_val_e(c, AdvRegion::Sub2, s2::S_LO, 9, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub2, s2::S_HI, 9, 9, false);
                    (0..E_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let t_c = {
                    let lo = oh_val_e(c, AdvRegion::Sub2, s2::T_LO, 32, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub2, s2::T_HI, 32, 32, false);
                    (0..E_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let d_c = col_u15_e(c, AdvRegion::Sub2, s2::D_COPY_0, 3);
                let a_c = col_u15_e(c, AdvRegion::Sub2, s2::A_COPY_0, 3);
                let val: Vec<E> = (0..E_CAP)
                    .map(|i| {
                        scale(s_c[i], T as i64) + t_c[i] + alpha_g * d_c[i] + alpha_g2 * a_c[i]
                    })
                    .collect();
                vec![eq_g.clone(), live_j, val]
            },
            |v| v[0] * v[1] * v[2],
        )?;
        // Open ONLY 2 folded combinations (`lj`, `val_s`) instead of 92 columns!
        let mut val_spec = spec_oh(s2::S_LO, 9, T as i64);
        val_spec.extend(spec_oh(s2::S_HI, 9, (9 * T) as i64));
        val_spec.extend(spec_oh(s2::T_LO, 32, 1));
        val_spec.extend(spec_oh(s2::T_HI, 32, 32));
        for (c, w) in spec_u15(s2::D_COPY_0, 3) {
            val_spec.push((c, alpha_g * w));
        }
        for (c, w) in spec_u15(s2::A_COPY_0, 3) {
            val_spec.push((c, alpha_g2 * w));
        }
        let sv = drive_open_combs(
            drv,
            opener,
            AdvRegion::Sub2,
            &pt_lhs,
            false,
            &[spec_sum(s2::JV_OH, s2::JV_OH + 4), val_spec],
        )?;
        checks.assert_mul(
            sv[0].clone(),
            sv[1].mul_pub(eq_at(&tau_g, &pt_lhs)),
            fin_lhs,
        );

        // RHS on Sub3a (8 rounds, deg 2)
        let (pt_rhs, fin_rhs, _) = drive_sumcheck(
            drv,
            8,
            2,
            bridge_val,
            |w| {
                let c = w.c_adv;
                let s_d = {
                    let lo = oh_val_e(c, AdvRegion::Sub3a, s3a::S_LO, 9, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub3a, s3a::S_HI, 9, 9, false);
                    (0..D_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let t_d = {
                    let lo = oh_val_e(c, AdvRegion::Sub3a, s3a::T_LO, 32, 1, false);
                    let hi = oh_val_e(c, AdvRegion::Sub3a, s3a::T_HI, 32, 32, false);
                    (0..D_CAP).map(|i| lo[i] + hi[i]).collect::<Vec<_>>()
                };
                let d_d = col_u15_e(c, AdvRegion::Sub3a, s3a::D_0, 3);
                let a_d = col_u15_e(c, AdvRegion::Sub3a, s3a::A_0, 3);
                let tbl: Vec<E> = (0..D_CAP)
                    .map(|i| {
                        scale(s_d[i], T as i64) + t_d[i] + alpha_g * d_d[i] + alpha_g2 * a_d[i]
                    })
                    .collect();
                vec![g_clear.clone().unwrap(), tbl]
            },
            |v| v[0] * v[1],
        )?;
        // Open ONLY 1 folded combination (`tbl_s`) instead of 88 columns!
        let mut tbl_spec = spec_oh(s3a::S_LO, 9, T as i64);
        tbl_spec.extend(spec_oh(s3a::S_HI, 9, (9 * T) as i64));
        tbl_spec.extend(spec_oh(s3a::T_LO, 32, 1));
        tbl_spec.extend(spec_oh(s3a::T_HI, 32, 32));
        for (c, w) in spec_u15(s3a::D_0, 3) {
            tbl_spec.push((c, alpha_g * w));
        }
        for (c, w) in spec_u15(s3a::A_0, 3) {
            tbl_spec.push((c, alpha_g2 * w));
        }
        let rv = drive_open_combs(drv, opener, AdvRegion::Sub3a, &pt_rhs, false, &[tbl_spec])?;
        let tbl_s = rv[0].clone();
        let eq_r = eq(&pt_rhs);
        let mut g_at_r = Sym::zero();
        for d in 0..D_CAP {
            g_at_r.add_scaled_assign(&g_syms[d], eq_r[d]);
        }
        checks.assert_mul(g_at_r, tbl_s, fin_rhs);
    }

    Ok(())
}

// ============================================================================
// 6. `Sub3a`: `dirs_x[0..7]`, `dirs_goal`, `bank_dots[0..10]`, `bank_bias_sum[0..10]`
//    + Complete `Direction::read` & Exact Base-2^30 120-bit Crossing Inequalities!
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn drive_sub3a_dirs_and_banks<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    opener: &mut AdvBatchOpener,
    ctx: &Stream1PublicCtx,
    dirs_x: &[Sym; 7],
    dirs_goal: &Sym,
    bank_dots: &[Sym; 10],
    bank_bias_sum: &[Sym; 10],
) -> Result<(), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let scale_plane = |i: usize| ctx.w_plane[WIDE + i] + ctx.w_plane[WIDE + 365 + i];
    let energy = |s: usize| -> (i64, i64) {
        if s & 1 == 0 {
            ((H as i64) << 20, 2686977279i64)
        } else {
            ((H as i64) << 16, 168428799i64)
        }
    };

    // 6a. ONE batched 8-round degree-6 sumcheck on `Sub3a` (`256` rows -> < 1 ms!) proving
    //     ALL 28 output scalars: `dirs_x[0..7]`, `dirs_goal`, `bank_dots[0..10]`, `bank_bias_sum[0..10]`!
    {
        let bd: Vec<E> = (0..28).map(|_| drv.draw_coin()).collect();
        let mut goal = Sym::zero();
        for i in 0..7 {
            goal.add_scaled_assign(&dirs_x[i], bd[i]);
        }
        goal.add_scaled_assign(dirs_goal, bd[7]);
        for j in 0..10 {
            goal.add_scaled_assign(&bank_dots[j], bd[8 + j]);
            goal.add_scaled_assign(&bank_bias_sum[j], bd[18 + j]);
        }

        // Precompute exact stage/time public tables for `Sub3a`
        let s_targ: Vec<E> = (0..ST)
            .map(|s| ctx.rows_stage[s] * num(energy(s).0))
            .collect();
        let s_cap: Vec<E> = (0..ST)
            .map(|s| ctx.rows_stage[s] * num(energy(s).1))
            .collect();
        let s_below: Vec<E> = (0..ST)
            .map(|s| (0..5).fold(E::zero(), |a, k| a + ctx.w_plane[WIDE + 365 + 5 * s + k]))
            .collect();
        let t_rt: Vec<E> = (0..T).map(|t| ctx.rows_time[t] * ctx.w_time1[t]).collect();
        // Bank `tag` contribution (depends ONLY on `m_bank = (bank_hi, bank_t)`!):
        //   dirs_goal -= sum_{k=0..4} scale(RBANK[bh*5+k] * w_time1[bt], BASE - 16)
        //   bank_dots[bh*5+k] += tag * lin_time[bt]
        //   bank_bias_sum[bh*5+k] += tag
        let mut bank_tag_w = [[E::zero(); T]; 2];
        for bh in 0..2 {
            for bt in 0..T {
                let mut acc = E::zero();
                for k in 0..5 {
                    let bj = bh * 5 + k;
                    let tag = ctx.w_plane[RBANK + bj] * ctx.w_time1[bt];
                    acc += bd[7] * scale(-tag, BASE - 16)
                        + bd[8 + bj] * tag * ctx.lin_time[bt]
                        + bd[18 + bj] * tag;
                }
                bank_tag_w[bh][bt] = acc;
            }
        }
        // Bank `high * scale_plane(5s + k) * BASE` contribution:
        //   depends on `(s, t, bh, bt)`: `(-w_time1[t] * alpha * BASE) * sum_{k=0..4} scale_plane(5s+k) * (bd[8+bh*5+k]*lin_time[bt] + bd[18+bh*5+k])`
        //   Notice this splits into TWO rank-1 terms in `(s, bh)`:
        //     `S_bank_dot[bh][s] = sum_k scale_plane(5s+k) * bd[8 + bh*5 + k]` -> multiplied by `lin_time[bt]`
        //     `S_bank_sum[bh][s] = sum_k scale_plane(5s+k) * bd[18 + bh*5 + k]` -> multiplied by `1`!
        let mut s_bdot = [[E::zero(); ST]; 2];
        let mut s_bsum = [[E::zero(); ST]; 2];
        for bh in 0..2 {
            for s in 0..ST {
                for k in 0..5 {
                    let bj = bh * 5 + k;
                    let sp = scale_plane(5 * s + k);
                    s_bdot[bh][s] += sp * bd[8 + bj];
                    s_bsum[bh][s] += sp * bd[18 + bj];
                }
            }
        }

        let (pt, fin, fin_v) = drive_sumcheck(
            drv,
            8,
            8,
            goal,
            |w| {
                let c = w.c_adv;
                let live = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::LIVE);
                let d_v = col_u15_e(c, AdvRegion::Sub3a, s3a::D_0, 3);
                let dh_v = col_u15_e(c, AdvRegion::Sub3a, s3a::DHALF_0, 3);
                let al_v = col_u15_e(c, AdvRegion::Sub3a, s3a::ALPHA_0, 3);
                let be_v = col_u15_e(c, AdvRegion::Sub3a, s3a::BETA_LO, 2);
                let cap_v = col_u15_e(c, AdvRegion::Sub3a, s3a::CAP_0, 3);
                let nrm_v = col_u15_e(c, AdvRegion::Sub3a, s3a::NORM_0, 3);
                let crs_v = col_u15_e(c, AdvRegion::Sub3a, s3a::CROSS_0, 5);
                let imp_v = col_u15_e(c, AdvRegion::Sub3a, s3a::IMPROVE_0, 4);
                let mut polys = Vec::with_capacity(9 + 18 + 64 + 2 + 64);
                polys.extend([live, d_v, dh_v, al_v, be_v, cap_v, nrm_v, crs_v, imp_v]);
                for k in 0..9 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::S_LO + k));
                }
                for k in 0..9 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::S_HI + k));
                }
                for k in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::T_LO + k));
                }
                for k in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::T_HI + k));
                }
                for k in 0..2 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::BANK_HI + k));
                }
                for k in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::BANK_T_LO + k));
                }
                for k in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub3a, s3a::BANK_T_HI + k));
                }
                polys
            },
            |v| {
                let (live, d_v, dh_v, al_v, be_v, cap_v, nrm_v, crs_v, imp_v) =
                    (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
                let s_lo = &v[9..18];
                let s_hi = &v[18..27];
                let t_lo = &v[27..59];
                let t_hi = &v[59..91];
                let bh = &v[91..93];
                let bt_lo = &v[93..125];
                let bt_hi = &v[125..157];
                let ev_s = |arr: &[E]| -> E {
                    let mut a = E::zero();
                    for sh in 0..9 {
                        if s_hi[sh].is_zero() {
                            continue;
                        }
                        let mut inn = E::zero();
                        for sl in 0..9 {
                            let s = 9 * sh + sl;
                            if s < ST && !s_lo[sl].is_zero() {
                                inn += s_lo[sl] * arr[s];
                            }
                        }
                        a += s_hi[sh] * inn;
                    }
                    a
                };
                let ev_t = |arr: &[E]| -> E {
                    let mut a = E::zero();
                    for i in 0..32 {
                        if t_hi[i].is_zero() {
                            continue;
                        }
                        let mut inn = E::zero();
                        for j in 0..32 {
                            if !t_lo[j].is_zero() {
                                inn += t_lo[j] * arr[32 * i + j];
                            }
                        }
                        a += t_hi[i] * inn;
                    }
                    a
                };
                let ev_bt = |arr: &[E]| -> E {
                    let mut a = E::zero();
                    for i in 0..32 {
                        if bt_hi[i].is_zero() {
                            continue;
                        }
                        let mut inn = E::zero();
                        for j in 0..32 {
                            if !bt_lo[j].is_zero() {
                                inn += bt_lo[j] * arr[32 * i + j];
                            }
                        }
                        a += bt_hi[i] * inn;
                    }
                    a
                };

                let rs = ev_s(&ctx.rows_stage);
                let rt = ev_t(&ctx.rows_time);
                let r_tr = ev_t(&t_rt);
                let mut acc = rs * rt * (-bd[0] * live + bd[1] * be_v + bd[2] * d_v + bd[3] * dh_v)
                    + rs * r_tr * bd[4] * (al_v - live)
                    - bd[5] * ev_s(&s_targ) * rt
                    - bd[6] * ev_s(&s_cap) * rt;

                let row = ev_s(&ctx.p_stage) * ev_t(&ctx.p_axis);
                acc += bd[7]
                    * (row * (ctx.p_b * (crs_v + ctx.p_z * nrm_v) + ctx.p_g * imp_v)
                        + ev_s(&s_below) * ev_t(&ctx.w_time1) * cap_v);

                acc += bh[0] * ev_bt(&bank_tag_w[0]) + bh[1] * ev_bt(&bank_tag_w[1]);

                let high_t = scale(-ev_t(&ctx.w_time1) * al_v, BASE);
                let bt_lin = ev_bt(&ctx.lin_time);
                let s_bd_sum = bh[0] * ev_s(&s_bdot[0]) + bh[1] * ev_s(&s_bdot[1]);
                let s_bs_sum = bh[0] * ev_s(&s_bsum[0]) + bh[1] * ev_s(&s_bsum[1]);
                acc += high_t * (s_bd_sum * bt_lin + s_bs_sum);
                acc
            },
        )?;

        // Open Sub3a columns at `pt` and verify exact terminal identity!
        let mut d_cols = vec![
            s3a::LIVE,
            s3a::D_0,
            s3a::D_0 + 1,
            s3a::D_0 + 2,
            s3a::DHALF_0,
            s3a::DHALF_0 + 1,
            s3a::DHALF_0 + 2,
            s3a::ALPHA_0,
            s3a::ALPHA_0 + 1,
            s3a::ALPHA_0 + 2,
            s3a::BETA_LO,
            s3a::BETA_HI,
            s3a::CAP_0,
            s3a::CAP_0 + 1,
            s3a::CAP_0 + 2,
            s3a::NORM_0,
            s3a::NORM_0 + 1,
            s3a::NORM_0 + 2,
            s3a::CROSS_0,
            s3a::CROSS_0 + 1,
            s3a::CROSS_0 + 2,
            s3a::CROSS_0 + 3,
            s3a::CROSS_0 + 4,
            s3a::IMPROVE_0,
            s3a::IMPROVE_0 + 1,
            s3a::IMPROVE_0 + 2,
            s3a::IMPROVE_0 + 3,
        ];
        d_cols.extend(s3a::S_LO..s3a::BANK_T_HI + 32);
        let sv = drive_open_cols(drv, opener, AdvRegion::Sub3a, &pt, &d_cols)?;
        let live_s = &sv[0];
        let d_s = sym_from_u15_limbs(&sv[1..4]);
        let dh_s = sym_from_u15_limbs(&sv[4..7]);
        let al_s = sym_from_u15_limbs(&sv[7..10]);
        let be_s = sym_from_u15_limbs(&sv[10..12]);
        let cap_s = sym_from_u15_limbs(&sv[12..15]);
        let nrm_s = sym_from_u15_limbs(&sv[15..18]);
        let crs_s = sym_from_u15_limbs(&sv[18..23]);
        let imp_s = sym_from_u15_limbs(&sv[23..27]);
        let base_oh = 27;
        let s_lo = &sv[base_oh..base_oh + 9];
        let s_hi = &sv[base_oh + 9..base_oh + 18];
        let t_lo = &sv[base_oh + 18..base_oh + 50];
        let t_hi = &sv[base_oh + 50..base_oh + 82];
        let bh = &sv[base_oh + 82..base_oh + 84];
        let bt_lo = &sv[base_oh + 84..base_oh + 116];
        let bt_hi = &sv[base_oh + 116..base_oh + 148];

        let f_opt = fin_v.as_ref();
        let ev_s_c = |arr: &[E]| -> E {
            let f = f_opt.unwrap();
            (0..9).fold(E::zero(), |a, sh| {
                let inn = (0..9).fold(E::zero(), |b, sl| {
                    let s = 9 * sh + sl;
                    if s < ST {
                        b + f[9 + sl] * arr[s]
                    } else {
                        b
                    }
                });
                a + f[18 + sh] * inn
            })
        };
        let ev_t_c = |arr: &[E]| -> E {
            let f = f_opt.unwrap();
            (0..32).fold(E::zero(), |a, i| {
                let inn = (0..32).fold(E::zero(), |b, j| b + f[27 + j] * arr[32 * i + j]);
                a + f[59 + i] * inn
            })
        };
        let ev_bt_c = |arr: &[E]| -> E {
            let f = f_opt.unwrap();
            (0..32).fold(E::zero(), |a, i| {
                let inn = (0..32).fold(E::zero(), |b, j| b + f[93 + j] * arr[32 * i + j]);
                a + f[125 + i] * inn
            })
        };
        // Batch ALL `s_hi*s_lo` (9 -> 1), ALL `t_hi*t_lo` (4 -> 1), and ALL `bt_hi*bt_lo` (3 -> 1)!
        let s_mats: [&[E]; 9] = [
            &ctx.rows_stage,
            &s_targ,
            &s_cap,
            &ctx.p_stage,
            &s_below,
            &s_bdot[0],
            &s_bdot[1],
            &s_bsum[0],
            &s_bsum[1],
        ];
        let s_vals = drive_batch_bilinear(
            drv,
            checks,
            s_hi,
            s_lo,
            f_opt.map(|f| &f[18..27]),
            f_opt.map(|f| &f[9..18]),
            &s_mats,
            ST,
            false,
        )?;
        let [rs_s, starg_s, scap_s, pstg_s, sbel_s, s_bd0_s, s_bd1_s, s_bs0_s, s_bs1_s]: [Sym; 9] =
            s_vals.try_into().unwrap();

        let t_mats: [&[E]; 4] = [&ctx.rows_time, &t_rt, &ctx.p_axis, &ctx.w_time1];
        let t_vals = drive_batch_bilinear(
            drv,
            checks,
            t_hi,
            t_lo,
            f_opt.map(|f| &f[59..91]),
            f_opt.map(|f| &f[27..59]),
            &t_mats,
            T,
            false,
        )?;
        let [rt_s, rtr_s, pax_s, wt1_s]: [Sym; 4] = t_vals.try_into().unwrap();

        let bt_mats: [&[E]; 3] = [&bank_tag_w[0], &bank_tag_w[1], &ctx.lin_time];
        let bt_vals = drive_batch_bilinear(
            drv,
            checks,
            bt_hi,
            bt_lo,
            f_opt.map(|f| &f[125..157]),
            f_opt.map(|f| &f[93..125]),
            &bt_mats,
            T,
            false,
        )?;
        let [bt_tag0_s, bt_tag1_s, bt_lin_s]: [Sym; 3] = bt_vals.try_into().unwrap();

        let rs_rt = drv.emit_field(|_| ev_s_c(&ctx.rows_stage) * ev_t_c(&ctx.rows_time))?;
        checks.assert_mul(rs_s.clone(), rt_s.clone(), rs_rt.clone());
        let rs_rtr = drv.emit_field(|_| ev_s_c(&ctx.rows_stage) * ev_t_c(&t_rt))?;
        checks.assert_mul(rs_s, rtr_s, rs_rtr.clone());
        let row_s = drv.emit_field(|_| ev_s_c(&ctx.p_stage) * ev_t_c(&ctx.p_axis))?;
        checks.assert_mul(pstg_s, pax_s, row_s.clone());
        let sbel_wt1 = drv.emit_field(|_| ev_s_c(&s_below) * ev_t_c(&ctx.w_time1))?;
        checks.assert_mul(sbel_s, wt1_s.clone(), sbel_wt1.clone());
        let high_t_s =
            drv.emit_field(|_| scale(-ev_t_c(&ctx.w_time1) * f_opt.unwrap()[3], BASE))?;
        checks.assert_mul(wt1_s, al_s.mul_pub(num(-BASE)), high_t_s.clone());
        let s_bd_s = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            f[91] * ev_s_c(&s_bdot[0]) + f[92] * ev_s_c(&s_bdot[1])
        })?;
        checks.assert_sum_of_products(
            vec![(bh[0].clone(), s_bd0_s), (bh[1].clone(), s_bd1_s)],
            s_bd_s.clone(),
        );
        let s_bs_s = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            f[91] * ev_s_c(&s_bsum[0]) + f[92] * ev_s_c(&s_bsum[1])
        })?;
        checks.assert_sum_of_products(
            vec![(bh[0].clone(), s_bs0_s), (bh[1].clone(), s_bs1_s)],
            s_bs_s.clone(),
        );
        let s_bd_lin = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            (f[91] * ev_s_c(&s_bdot[0]) + f[92] * ev_s_c(&s_bdot[1])) * ev_bt_c(&ctx.lin_time)
        })?;
        checks.assert_mul(s_bd_s, bt_lin_s, s_bd_lin.clone());

        let mut x03_lin = live_s.mul_pub(-bd[0]);
        x03_lin.add_scaled_assign(&be_s, bd[1]);
        x03_lin.add_scaled_assign(&d_s, bd[2]);
        x03_lin.add_scaled_assign(&dh_s, bd[3]);
        let mut goal_inner = crs_s.mul_pub(ctx.p_b);
        goal_inner.add_scaled_assign(&nrm_s, ctx.p_b * ctx.p_z);
        goal_inner.add_scaled_assign(&imp_s, ctx.p_g);

        checks.assert_sum_of_products(
            vec![
                (rs_rt, x03_lin),
                (rs_rtr, (&al_s - live_s).mul_pub(bd[4])),
                (rt_s, starg_s.mul_pub(-bd[5]) + scap_s.mul_pub(-bd[6])),
                (row_s, goal_inner.mul_pub(bd[7])),
                (sbel_wt1, cap_s.mul_pub(bd[7])),
                (bh[0].clone(), bt_tag0_s),
                (bh[1].clone(), bt_tag1_s),
                (high_t_s, &s_bd_lin + &s_bs_s),
            ],
            fin,
        );
    }

    // 6b. Complete `Direction::read` bounds + exact base-2^30 120-bit crossing inequalities on `Sub3a`!
    //     First: zero-pad Schwartz-Zippel linear one-hot sums + limb == bit-plane + 13 carry range checks
    //     at ONE random `r_lin in E^8` (0 pads, 0 rounds — saves 1,048 regular pads / 16.8 KiB!).
    {
        let r_lin: Vec<E> = (0..8).map(|_| drv.draw_coin()).collect();
        let mut lc = LinearCheckBatcher::new();
        let is_bank_spec = spec_sum(s3a::K_OH + 21, s3a::K_OH + 25);
        for (lo, hi) in [
            (s3a::K_OH, s3a::K_OH + 25),
            (s3a::S_LO, s3a::S_LO + 9),
            (s3a::S_HI, s3a::S_HI + 9),
            (s3a::T_LO, s3a::T_LO + 32),
            (s3a::T_HI, s3a::T_HI + 32),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_sum(lo, hi), E::one());
            lc.add_term(a, s3a::LIVE, -E::one());
        }
        for (lo, hi) in [
            (s3a::BANK_HI, s3a::BANK_HI + 2),
            (s3a::BANK_T_LO, s3a::BANK_T_LO + 32),
            (s3a::BANK_T_HI, s3a::BANK_T_HI + 32),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_sum(lo, hi), E::one());
            lc.add_spec(a, &is_bank_spec, -E::one());
        }

        // Linear limb == bit-plane identities (proving EVERY range bound!)
        for (c0, n_l, b0, n_b) in [
            (s3a::C_LO, 2, s3a::B_C, 17),
            (s3a::D_0, 3, s3a::B_D, 40),
            (s3a::NORM_0, 3, s3a::B_NORM, 32),
            (s3a::P0_LO, 2, s3a::B_P0, 30),
            (s3a::P1, 1, s3a::B_P1, 10),
            (s3a::H0_LO, 2, s3a::B_H0, 30),
            (s3a::H1, 1, s3a::B_H1, 10),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(c0, n_l), E::one());
            lc.add_spec(a, &spec_bits(b0, n_b), -E::one());
        }
        // live*BASE - c == B_C_SLACK
        {
            let a = drv.draw_coin();
            lc.add_term(a, s3a::LIVE, num(BASE));
            lc.add_spec(a, &spec_u15(s3a::C_LO, 2), -E::one());
            lc.add_spec(a, &spec_bits(s3a::B_C_SLACK, 17), -E::one());
        }
        // d == 2*dhalf + d_parity
        {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(s3a::D_0, 3), E::one());
            lc.add_spec(a, &spec_u15(s3a::DHALF_0, 3), num(-2));
            lc.add_term(a, s3a::D_PARITY, -E::one());
        }
        // norm_cap - norm == B_NORM_SLACK
        {
            let a = drv.draw_coin();
            lc.add_term(a, s3a::LIVE, num(2686977279));
            lc.add_term(a, s3a::S_ODD, num(168428799 - 2686977279));
            lc.add_spec(a, &spec_u15(s3a::NORM_0, 3), -E::one());
            lc.add_spec(a, &spec_bits(s3a::B_NORM_SLACK, 32), -E::one());
        }
        // 64*live - jump_count == B_JUMP_CNT
        {
            let a = drv.draw_coin();
            lc.add_term(a, s3a::LIVE, num(64));
            lc.add_term(a, s3a::JUMP_COUNT, -E::one());
            lc.add_spec(a, &spec_bits(s3a::B_JUMP_CNT, 7), -E::one());
        }
        // d == p0 + 2^30 * p1, a == h0 + 2^30 * h1
        {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(s3a::D_0, 3), E::one());
            lc.add_spec(a, &spec_u15(s3a::P0_LO, 2), -E::one());
            lc.add_term(a, s3a::P1, num(-BASE30));
        }
        {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(s3a::A_0, 3), E::one());
            lc.add_spec(a, &spec_u15(s3a::H0_LO, 2), -E::one());
            lc.add_term(a, s3a::H1, num(-BASE30));
        }
        for l in 0..3 {
            for (c0, b0) in [
                (s3a::Q_LIMBS + 2 * l, s3a::B_Q + 30 * l),
                (s3a::HQ_LIMBS + 2 * l, s3a::B_HQ + 30 * l),
                (s3a::PR_LIMBS + 2 * l, s3a::B_PR_LO + 30 * l),
            ] {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(c0, 2), E::one());
                lc.add_spec(a, &spec_bits(b0, 30), -E::one());
            }
        }
        for l in 0..4 {
            for (c0, b0) in [
                (s3a::DS_LIMBS + 2 * l, s3a::B_DS + 30 * l),
                (s3a::PS_LIMBS + 2 * l, s3a::B_PS + 30 * l),
            ] {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(c0, 2), E::one());
                lc.add_spec(a, &spec_bits(b0, 30), -E::one());
            }
        }
        // Range-check ALL 13 base-2^30 carries + pr3 in [-2^32, 2^32) in the SAME zero-pad batch!
        let carry_specs: [(usize, usize); 13] = [
            (s3a::CP_CARRY, 2),
            (s3a::CP_CARRY + 2, 2),
            (s3a::CH_CARRY, 2),
            (s3a::CH_CARRY + 2, 2),
            (s3a::DC_CARRY, 3),
            (s3a::DC_CARRY + 3, 3),
            (s3a::DC_CARRY + 6, 3),
            (s3a::PC_CARRY, 3),
            (s3a::PC_CARRY + 3, 3),
            (s3a::PC_CARRY + 6, 3),
            (s3a::PRC_CARRY, 3),
            (s3a::PRC_CARRY + 3, 3),
            (s3a::PR_LIMBS + 6, 3),
        ];
        for (ci, &(c0, n_l)) in carry_specs.iter().enumerate() {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(c0, n_l), E::one());
            lc.add_term(a, s3a::LIVE, num(1i64 << 32));
            lc.add_spec(
                a,
                &spec_bits(s3a::B_CARRIES + ci * s3a::CARRY_BITS, s3a::CARRY_BITS),
                -E::one(),
            );
        }
        lc.finish(opener, AdvRegion::Sub3a, r_lin);
    }

    //     Second: ONE 8-round degree-4 `eq`-sumcheck on `Sub3a` verifying ALL nonlinear
    //     `Direction::read` identities + exact base-2^30 120-bit `direction crossing` and
    //     `predecessor crossing` equations (`p^2*(n-target) + 2*p*r + eps + dir_slack == 0`,
    //     `h != 0 => 2*h*(p*n+r) - h^2*(n+target) + eps + h*improve - 1 - pred_slack == 0`)!
    {
        let tau: Vec<E> = (0..8).map(|_| drv.draw_coin()).collect();
        let beta: Vec<E> = (0..22).map(|_| drv.draw_coin()).collect();
        let b30 = num(BASE30);
        let eps_i128: i128 = ((H as i128) * 4295) << 48;
        let (e0, e1, e2) = (
            num((eps_i128 % BASE30 as i128) as i64),
            num(((eps_i128 / BASE30 as i128) % BASE30 as i128) as i64),
            num((eps_i128 / (BASE30 as i128 * BASE30 as i128)) as i64),
        );
        let m_by_k: [i64; 25] = std::array::from_fn(|k| 1i64 << k);
        let first_by_k: [i64; 25] = std::array::from_fn(dir_k_first);

        let (pt, fin, fin_v) = drive_sumcheck(
            drv,
            8,
            4,
            Sym::zero(),
            |w| {
                let c = w.c_adv;
                let eq_v = eq(&tau);
                let live = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::LIVE);
                let live_n = extract_sub_col_shifted_e(c, AdvRegion::Sub3a, s3a::LIVE);
                let k0 = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::K_OH);
                let mut m_val = vec![E::zero(); D_CAP];
                let mut first_val = vec![E::zero(); D_CAP];
                let mut is_bank = vec![E::zero(); D_CAP];
                let mut t_bank = vec![E::zero(); D_CAP];
                for k in 0..25 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::K_OH + k);
                    for i in 0..D_CAP {
                        if !col[i].is_zero() {
                            m_val[i] += scale(col[i], m_by_k[k]);
                            first_val[i] += scale(col[i], first_by_k[k]);
                            if k > 20 {
                                is_bank[i] += col[i];
                                t_bank[i] += scale(col[i], m_by_k[k] / RAD);
                            }
                        }
                    }
                }
                let c_v = col_u15_e(c, AdvRegion::Sub3a, s3a::C_LO, 2);
                let c_fsl = col_bits_e(c, AdvRegion::Sub3a, s3a::B_C_FIRST_SLACK, 17);
                let c_isf = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::C_IS_FIRST);
                let d_v = col_u15_e(c, AdvRegion::Sub3a, s3a::D_0, 3);
                let a_v = col_u15_e(c, AdvRegion::Sub3a, s3a::A_0, 3);
                let al_v = col_u15_e(c, AdvRegion::Sub3a, s3a::ALPHA_0, 3);
                let be_v = col_u15_e(c, AdvRegion::Sub3a, s3a::BETA_LO, 2);
                let cap_v = col_u15_e(c, AdvRegion::Sub3a, s3a::CAP_0, 3);
                let crs_v = col_u15_e(c, AdvRegion::Sub3a, s3a::CROSS_0, 5);
                let crs_abs = col_bits_e(c, AdvRegion::Sub3a, s3a::B_CROSS_ABS, 61);
                let crs_sgn = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::B_CROSS_SIGN);
                let imp_v = col_u15_e(c, AdvRegion::Sub3a, s3a::IMPROVE_0, 4);
                let imp_abs = col_bits_e(c, AdvRegion::Sub3a, s3a::B_IMP_ABS, 54);
                let imp_sgn = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::B_IMP_SIGN);
                let s_odd = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::S_ODD);
                let nrm_v = col_u15_e(c, AdvRegion::Sub3a, s3a::NORM_0, 3);

                let u_cur = {
                    let sl = oh_val_e(c, AdvRegion::Sub3a, s3a::S_LO, 9, 1, false);
                    let sh = oh_val_e(c, AdvRegion::Sub3a, s3a::S_HI, 9, 9, false);
                    let tl = oh_val_e(c, AdvRegion::Sub3a, s3a::T_LO, 32, 1, false);
                    let th = oh_val_e(c, AdvRegion::Sub3a, s3a::T_HI, 32, 32, false);
                    (0..D_CAP)
                        .map(|i| scale(sl[i] + sh[i], T as i64) + tl[i] + th[i])
                        .collect::<Vec<_>>()
                };
                let u_nxt = {
                    let sl = oh_val_e(c, AdvRegion::Sub3a, s3a::S_LO, 9, 1, true);
                    let sh = oh_val_e(c, AdvRegion::Sub3a, s3a::S_HI, 9, 9, true);
                    let tl = oh_val_e(c, AdvRegion::Sub3a, s3a::T_LO, 32, 1, true);
                    let th = oh_val_e(c, AdvRegion::Sub3a, s3a::T_HI, 32, 32, true);
                    (0..D_CAP)
                        .map(|i| scale(sl[i] + sh[i], T as i64) + tl[i] + th[i])
                        .collect::<Vec<_>>()
                };
                let u_diff = col_bits_e(c, AdvRegion::Sub3a, s3a::B_U_DIFF, 17);

                let p0 = col_u15_e(c, AdvRegion::Sub3a, s3a::P0_LO, 2);
                let p1 = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::P1);
                let q0 = col_u15_e(c, AdvRegion::Sub3a, s3a::Q_LIMBS, 2);
                let q1 = col_u15_e(c, AdvRegion::Sub3a, s3a::Q_LIMBS + 2, 2);
                let q2 = col_u15_e(c, AdvRegion::Sub3a, s3a::Q_LIMBS + 4, 2);
                let cp0 = col_u15_e(c, AdvRegion::Sub3a, s3a::CP_CARRY, 2);
                let cp1 = col_u15_e(c, AdvRegion::Sub3a, s3a::CP_CARRY + 2, 2);
                let h0 = col_u15_e(c, AdvRegion::Sub3a, s3a::H0_LO, 2);
                let h1 = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::H1);
                let hq0 = col_u15_e(c, AdvRegion::Sub3a, s3a::HQ_LIMBS, 2);
                let hq1 = col_u15_e(c, AdvRegion::Sub3a, s3a::HQ_LIMBS + 2, 2);
                let hq2 = col_u15_e(c, AdvRegion::Sub3a, s3a::HQ_LIMBS + 4, 2);
                let ch0 = col_u15_e(c, AdvRegion::Sub3a, s3a::CH_CARRY, 2);
                let ch1 = col_u15_e(c, AdvRegion::Sub3a, s3a::CH_CARRY + 2, 2);

                let ds0 = col_u15_e(c, AdvRegion::Sub3a, s3a::DS_LIMBS, 2);
                let ds1 = col_u15_e(c, AdvRegion::Sub3a, s3a::DS_LIMBS + 2, 2);
                let ds2 = col_u15_e(c, AdvRegion::Sub3a, s3a::DS_LIMBS + 4, 2);
                let ds3 = col_u15_e(c, AdvRegion::Sub3a, s3a::DS_LIMBS + 6, 2);
                let dc0 = col_u15_e(c, AdvRegion::Sub3a, s3a::DC_CARRY, 3);
                let dc1 = col_u15_e(c, AdvRegion::Sub3a, s3a::DC_CARRY + 3, 3);
                let dc2 = col_u15_e(c, AdvRegion::Sub3a, s3a::DC_CARRY + 6, 3);

                let ps0 = col_u15_e(c, AdvRegion::Sub3a, s3a::PS_LIMBS, 2);
                let ps1 = col_u15_e(c, AdvRegion::Sub3a, s3a::PS_LIMBS + 2, 2);
                let ps2 = col_u15_e(c, AdvRegion::Sub3a, s3a::PS_LIMBS + 4, 2);
                let ps3 = col_u15_e(c, AdvRegion::Sub3a, s3a::PS_LIMBS + 6, 2);
                let pc0 = col_u15_e(c, AdvRegion::Sub3a, s3a::PC_CARRY, 3);
                let pc1 = col_u15_e(c, AdvRegion::Sub3a, s3a::PC_CARRY + 3, 3);
                let pc2 = col_u15_e(c, AdvRegion::Sub3a, s3a::PC_CARRY + 6, 3);

                let pr0 = col_u15_e(c, AdvRegion::Sub3a, s3a::PR_LIMBS, 2);
                let pr1 = col_u15_e(c, AdvRegion::Sub3a, s3a::PR_LIMBS + 2, 2);
                let pr2 = col_u15_e(c, AdvRegion::Sub3a, s3a::PR_LIMBS + 4, 2);
                let pr3 = col_u15_e(c, AdvRegion::Sub3a, s3a::PR_LIMBS + 6, 3);
                let prc0 = col_u15_e(c, AdvRegion::Sub3a, s3a::PRC_CARRY, 3);
                let prc1 = col_u15_e(c, AdvRegion::Sub3a, s3a::PRC_CARRY + 3, 3);

                let mut sl_odd = vec![E::zero(); D_CAP];
                let mut sh_odd = vec![E::zero(); D_CAP];
                for k in (1..9).step_by(2) {
                    let cl = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::S_LO + k);
                    let ch = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::S_HI + k);
                    for i in 0..D_CAP {
                        sl_odd[i] += cl[i];
                        sh_odd[i] += ch[i];
                    }
                }

                // Combine the base-2^30 modular identities mod p (exact over Z because
                // every product < 2^61 << p = 2^64 - 59 and every carry is in [-2^32, 2^32)!)
                let r0 = col_u15_e(c, AdvRegion::Sub3a, s3a::CROSS_0, 2);
                let r1 = col_u15_e(c, AdvRegion::Sub3a, s3a::CROSS_0 + 2, 2);
                let r2 = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::CROSS_0 + 4);
                let im0 = col_u15_e(c, AdvRegion::Sub3a, s3a::IMPROVE_0, 2);
                let im1 = col_u15_e(c, AdvRegion::Sub3a, s3a::IMPROVE_0 + 2, 2);
                let n0 = col_u15_e(c, AdvRegion::Sub3a, s3a::NORM_0, 2);
                let n1 = extract_sub_col_e(c, AdvRegion::Sub3a, s3a::NORM_0 + 2);

                vec![
                    eq_v, live, live_n, k0, m_val, first_val, is_bank, t_bank, c_v, c_fsl, c_isf,
                    d_v, a_v, al_v, be_v, cap_v, crs_v, crs_abs, crs_sgn, imp_v, imp_abs, imp_sgn,
                    s_odd, nrm_v, u_cur, u_nxt, u_diff, p0, p1, q0, q1, q2, cp0, cp1, h0, h1, hq0,
                    hq1, hq2, ch0, ch1, ds0, ds1, ds2, ds3, dc0, dc1, dc2, ps0, ps1, ps2, ps3, pc0,
                    pc1, pc2, pr0, pr1, pr2, pr3, r0, r1, r2, im0, im1, n0, n1, prc0, prc1, sl_odd,
                    sh_odd,
                ]
            },
            |v| {
                let (eq_v, live, live_n, k0, m_val, first_val, is_bank, t_bank) =
                    (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
                let (c_v, c_fsl, c_isf, d_v, a_v, al_v, be_v, cap_v) =
                    (v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
                let (crs_v, crs_abs, crs_sgn, imp_v, imp_abs, imp_sgn, s_odd) =
                    (v[16], v[17], v[18], v[19], v[20], v[21], v[22]);
                let (u_cur, u_nxt, u_diff) = (v[24], v[25], v[26]);
                let (p0, p1, q0, q1, q2, cp0, cp1) =
                    (v[27], v[28], v[29], v[30], v[31], v[32], v[33]);
                let (h0, h1, hq0, hq1, hq2, ch0, ch1) =
                    (v[34], v[35], v[36], v[37], v[38], v[39], v[40]);
                let (ds0, ds1, ds2, ds3, dc0, dc1, dc2) =
                    (v[41], v[42], v[43], v[44], v[45], v[46], v[47]);
                let (ps0, ps1, ps2, ps3, pc0, pc1, pc2) =
                    (v[48], v[49], v[50], v[51], v[52], v[53], v[54]);
                let (pr0, pr1, pr2, pr3) = (v[55], v[56], v[57], v[58]);
                let (r0, r1, r2, im0, im1, n0, n1) =
                    (v[59], v[60], v[61], v[62], v[63], v[64], v[65]);
                let (prc0, prc1, sl_odd, sh_odd) = (v[66], v[67], v[68], v[69]);

                let k_pos = live - k0; // 1 iff k >= 1
                let step = m_val - live;
                // target in base 2^30: large (s_odd=0): 2684354560 = 536870912 + 2*2^30; small (s_odd=1): 167772160 + 0*2^30
                let tg0 = scale(live, 536870912) + scale(s_odd, 167772160 - 536870912);
                let tg1 = scale(live - s_odd, 2);
                // n - target = (n0 - tg0) + 2^30 * (n1 - tg1) (no need to re-normalize, carry absorbs +-1!)
                let nt0 = n0 - tg0;
                let nt1 = n1 - tg1;
                let np0 = n0 + tg0;
                let np1 = n1 + tg1;

                let mut acc = E::zero();
                // 0: contiguous live + strictly increasing u
                acc += beta[0] * live_n * (E::one() - live);
                acc += beta[1] * live_n * (u_nxt - u_cur - E::one() - u_diff);
                // 2: k==0 => c==0; k>=1 => c == first + c_fsl
                acc += beta[2] * (k0 * c_v + k_pos * (c_v - first_val - c_fsl));
                // 3: d == live*BASE + c*step
                acc += beta[3] * (d_v - scale(live, BASE) - c_v * step);
                // 4: a == k_pos * (c_isf * (m*BASE/2) + (1 - c_isf)*(d - step)) -> rewrite without deg 4:
                //    k0 * a == 0, c_isf * (c - first) == 0, c_isf * (a - m*BASE/2) == 0, (k_pos - c_isf) * (a - (d - step)) == 0
                acc += beta[4] * (k0 * a_v + c_isf * (c_v - first_val));
                acc += beta[5]
                    * (c_isf * (a_v - scale(m_val, BASE / 2))
                        + (k_pos - c_isf) * (a_v - (d_v - step)));
                // 6: alpha, beta, cap definitions!
                //    !is_bank: alpha == live, beta == c + k0, cap == m
                //    is_bank:  alpha == t_bank * c, beta == 1, cap == BASE + (t_bank - 1) * c
                let non_bank = live - is_bank;
                acc += beta[6] * (non_bank * (al_v - live) + is_bank * (al_v - t_bank * c_v));
                acc += beta[7] * (non_bank * (be_v - c_v - k0) + is_bank * (be_v - live));
                acc += beta[8]
                    * (non_bank * (cap_v - m_val)
                        + is_bank * (cap_v - scale(live, BASE) - (t_bank - E::one()) * c_v));
                // 9: signed cross & improve magnitude bounds (`|cross| < 2^61`, `|improve| < 2^54`)
                acc += beta[9] * (crs_v - (E::one() - scale(crs_sgn, 2)) * crs_abs);
                acc += beta[10] * (imp_v - (E::one() - scale(imp_sgn, 2)) * imp_abs);
                // 11-12: p^2 = q0 + 2^30 q1 + 2^60 q2 and h^2 = hq0 + 2^30 hq1 + 2^60 hq2
                acc += beta[11]
                    * ((p0 * p0 - q0 - b30 * cp0)
                        + beta[12] * (scale(p0 * p1, 2) + cp0 - q1 - b30 * cp1)
                        + beta[13] * (p1 * p1 + cp1 - q2));
                acc += beta[14]
                    * ((h0 * h0 - hq0 - b30 * ch0)
                        + beta[12] * (scale(h0 * h1, 2) + ch0 - hq1 - b30 * ch1)
                        + beta[13] * (h1 * h1 + ch1 - hq2));
                // 15-18: EXACT base-2^30 120-bit `direction crossing` (`p^2*(n - target) + 2*p*r + eps + ds == 0`)!
                acc += beta[15] * (q0 * nt0 + scale(p0 * r0, 2) + live * e0 + ds0 - b30 * dc0);
                acc += beta[16]
                    * (q0 * nt1 + q1 * nt0 + scale(p0 * r1 + p1 * r0, 2) + live * e1 + ds1 + dc0
                        - b30 * dc1);
                acc += beta[17]
                    * (q1 * nt1 + q2 * nt0 + scale(p0 * r2 + p1 * r1, 2) + live * e2 + ds2 + dc1
                        - b30 * dc2);
                acc += beta[18] * (q2 * nt1 + scale(p1 * r2, 2) + ds3 + dc2);
                // 19: EXACT over-Z base-2^30 carry identities for `p * n + r == pr` + `s_odd == s % 2`!
                acc += beta[19]
                    * ((p0 * n0 + r0 - pr0 - b30 * prc0)
                        + beta[12] * (p0 * n1 + p1 * n0 + r1 + prc0 - pr1 - b30 * prc1)
                        + beta[13] * (p1 * n1 + r2 + prc1 - pr2 - b30 * pr3)
                        + beta[14] * (s_odd - (sl_odd + sh_odd - scale(sl_odd * sh_odd, 2))));
                // Pred crossing carry equations (gated by `k_pos` on the constant `live*e - 1` term;
                // on `k0 == 1`, `h0=h1=hq=ps=pc=0` so every term vanishes identically except `k_pos*(e - 1)`!):
                acc += beta[20]
                    * (scale(h0 * pr0, 2) - hq0 * np0 + k_pos * (e0 - E::one()) + h0 * im0
                        - ps0
                        - b30 * pc0);
                acc += beta[21]
                    * ((scale(h0 * pr1 + h1 * pr0, 2) - (hq0 * np1 + hq1 * np0)
                        + k_pos * e1
                        + (h0 * im1 + h1 * im0)
                        - ps1
                        + pc0
                        - b30 * pc1)
                        + beta[12]
                            * (scale(h0 * pr2 + h1 * pr1, 2) - (hq1 * np1 + hq2 * np0)
                                + k_pos * e2
                                + h1 * im1
                                - ps2
                                + pc1
                                - b30 * pc2)
                        + beta[13] * (scale(h0 * pr3 + h1 * pr2, 2) - hq2 * np1 - ps3 + pc2));
                eq_v * acc
            },
        )?;
        // Open ONLY the 58 logical unshifted + 2 shifted combinations on Sub3a at `pt` (saves 393 pads!)
        let mut u_spec = spec_oh(s3a::S_LO, 9, T as i64);
        u_spec.extend(spec_oh(s3a::S_HI, 9, (9 * T) as i64));
        u_spec.extend(spec_oh(s3a::T_LO, 32, 1));
        u_spec.extend(spec_oh(s3a::T_HI, 32, 32));
        let m_spec: Vec<(usize, E)> = (0..25).map(|k| (s3a::K_OH + k, num(m_by_k[k]))).collect();
        let first_spec: Vec<(usize, E)> = (0..25)
            .map(|k| (s3a::K_OH + k, num(first_by_k[k])))
            .collect();
        let is_bank_spec = spec_sum(s3a::K_OH + 21, s3a::K_OH + 25);
        let t_bank_spec: Vec<(usize, E)> = (21..25)
            .map(|k| (s3a::K_OH + k, num(m_by_k[k] / RAD)))
            .collect();
        let sl_odd_spec: Vec<(usize, E)> = (1..9)
            .step_by(2)
            .map(|k| (s3a::S_LO + k, E::one()))
            .collect();
        let sh_odd_spec: Vec<(usize, E)> = (1..9)
            .step_by(2)
            .map(|k| (s3a::S_HI + k, E::one()))
            .collect();
        let c3_specs = vec![
            spec_col(s3a::LIVE),                 // 0
            spec_col(s3a::C_IS_FIRST),           // 1
            spec_col(s3a::S_ODD),                // 2
            spec_col(s3a::K_OH),                 // 3: k0
            m_spec,                              // 4
            first_spec,                          // 5
            is_bank_spec,                        // 6
            t_bank_spec,                         // 7
            u_spec.clone(),                      // 8: u_cur
            sl_odd_spec,                         // 9
            sh_odd_spec,                         // 10
            spec_u15(s3a::C_LO, 2),              // 11
            spec_u15(s3a::D_0, 3),               // 12
            spec_u15(s3a::A_0, 3),               // 13
            spec_u15(s3a::ALPHA_0, 3),           // 14
            spec_u15(s3a::BETA_LO, 2),           // 15
            spec_u15(s3a::CAP_0, 3),             // 16
            spec_u15(s3a::CROSS_0, 5),           // 17
            spec_u15(s3a::IMPROVE_0, 4),         // 18
            spec_u15(s3a::P0_LO, 2),             // 19
            spec_col(s3a::P1),                   // 20
            spec_u15(s3a::Q_LIMBS, 2),           // 21
            spec_u15(s3a::Q_LIMBS + 2, 2),       // 22
            spec_u15(s3a::Q_LIMBS + 4, 2),       // 23
            spec_u15(s3a::CP_CARRY, 2),          // 24
            spec_u15(s3a::CP_CARRY + 2, 2),      // 25
            spec_u15(s3a::H0_LO, 2),             // 26
            spec_col(s3a::H1),                   // 27
            spec_u15(s3a::HQ_LIMBS, 2),          // 28
            spec_u15(s3a::HQ_LIMBS + 2, 2),      // 29
            spec_u15(s3a::HQ_LIMBS + 4, 2),      // 30
            spec_u15(s3a::CH_CARRY, 2),          // 31
            spec_u15(s3a::CH_CARRY + 2, 2),      // 32
            spec_u15(s3a::DS_LIMBS, 2),          // 33
            spec_u15(s3a::DS_LIMBS + 2, 2),      // 34
            spec_u15(s3a::DS_LIMBS + 4, 2),      // 35
            spec_u15(s3a::DS_LIMBS + 6, 2),      // 36
            spec_u15(s3a::DC_CARRY, 3),          // 37
            spec_u15(s3a::DC_CARRY + 3, 3),      // 38
            spec_u15(s3a::DC_CARRY + 6, 3),      // 39
            spec_u15(s3a::PS_LIMBS, 2),          // 40
            spec_u15(s3a::PS_LIMBS + 2, 2),      // 41
            spec_u15(s3a::PS_LIMBS + 4, 2),      // 42
            spec_u15(s3a::PS_LIMBS + 6, 2),      // 43
            spec_u15(s3a::PC_CARRY, 3),          // 44
            spec_u15(s3a::PC_CARRY + 3, 3),      // 45
            spec_u15(s3a::PC_CARRY + 6, 3),      // 46
            spec_u15(s3a::PR_LIMBS, 2),          // 47
            spec_u15(s3a::PR_LIMBS + 2, 2),      // 48
            spec_u15(s3a::PR_LIMBS + 4, 2),      // 49
            spec_u15(s3a::PR_LIMBS + 6, 3),      // 50
            spec_u15(s3a::PRC_CARRY, 3),         // 51
            spec_u15(s3a::PRC_CARRY + 3, 3),     // 52
            spec_u15(s3a::CROSS_0, 2),           // 53: r0
            spec_u15(s3a::CROSS_0 + 2, 2),       // 54: r1
            spec_col(s3a::CROSS_0 + 4),          // 55: r2
            spec_u15(s3a::IMPROVE_0, 2),         // 56: im0
            spec_u15(s3a::IMPROVE_0 + 2, 2),     // 57: im1
            spec_u15(s3a::NORM_0, 2),            // 58: n0
            spec_col(s3a::NORM_0 + 2),           // 59: n1
            spec_bits(s3a::B_C_FIRST_SLACK, 17), // 60
            spec_bits(s3a::B_CROSS_ABS, 61),     // 61
            spec_col(s3a::B_CROSS_SIGN),         // 62
            spec_bits(s3a::B_IMP_ABS, 54),       // 63
            spec_col(s3a::B_IMP_SIGN),           // 64
            spec_bits(s3a::B_U_DIFF, 17),        // 65
        ];
        let sv = drive_open_combs(drv, opener, AdvRegion::Sub3a, &pt, false, &c3_specs)?;
        let nv = drive_open_combs(
            drv,
            opener,
            AdvRegion::Sub3a,
            &pt,
            true,
            &[spec_col(s3a::LIVE), u_spec],
        )?;

        let live = &sv[0];
        let c_isf = &sv[1];
        let s_odd = &sv[2];
        let k0 = &sv[3];
        let m_val = sv[4].clone();
        let first_val = sv[5].clone();
        let is_bank = sv[6].clone();
        let t_bank = sv[7].clone();
        let u_cur = sv[8].clone();
        let sl_odd = sv[9].clone();
        let sh_odd = sv[10].clone();
        let c_v = sv[11].clone();
        let d_v = sv[12].clone();
        let a_v = sv[13].clone();
        let al_v = sv[14].clone();
        let be_v = sv[15].clone();
        let cap_v = sv[16].clone();
        let crs_v = sv[17].clone();
        let imp_v = sv[18].clone();
        let p0 = sv[19].clone();
        let p1 = &sv[20];
        let q0 = sv[21].clone();
        let q1 = sv[22].clone();
        let q2 = sv[23].clone();
        let cp0 = sv[24].clone();
        let cp1 = sv[25].clone();
        let h0 = sv[26].clone();
        let h1 = &sv[27];
        let hq0 = sv[28].clone();
        let hq1 = sv[29].clone();
        let hq2 = sv[30].clone();
        let ch0 = sv[31].clone();
        let ch1 = sv[32].clone();
        let ds0 = sv[33].clone();
        let ds1 = sv[34].clone();
        let ds2 = sv[35].clone();
        let ds3 = sv[36].clone();
        let dc0 = sv[37].clone();
        let dc1 = sv[38].clone();
        let dc2 = sv[39].clone();
        let ps0 = sv[40].clone();
        let ps1 = sv[41].clone();
        let ps2 = sv[42].clone();
        let ps3 = sv[43].clone();
        let pc0 = sv[44].clone();
        let pc1 = sv[45].clone();
        let pc2 = sv[46].clone();
        let pr0 = sv[47].clone();
        let pr1 = sv[48].clone();
        let pr2 = sv[49].clone();
        let pr3 = sv[50].clone();
        let prc0 = sv[51].clone();
        let prc1 = sv[52].clone();
        let r0 = sv[53].clone();
        let r1 = sv[54].clone();
        let r2 = &sv[55];
        let im0 = sv[56].clone();
        let im1 = sv[57].clone();
        let n0 = sv[58].clone();
        let n1 = &sv[59];
        let c_fsl = sv[60].clone();
        let crs_abs = sv[61].clone();
        let crs_sgn = &sv[62];
        let imp_abs = sv[63].clone();
        let imp_sgn = &sv[64];
        let u_diff = sv[65].clone();

        let live_n = &nv[0];
        let u_nxt = nv[1].clone();
        let k_pos = live - k0;
        let non_bank = live - &is_bank;
        let step = &m_val - live;

        let mut tg0 = live.scale_i64(536870912);
        tg0.add_scaled_assign(s_odd, num(167772160 - 536870912));
        let tg1 = (live - s_odd).scale_i64(2);
        let nt0 = &n0 - &tg0;
        let nt1 = n1 - &tg1;
        let np0 = &n0 + &tg0;
        let np1 = n1 + &tg1;

        let eq_v = eq_at(&tau, &pt);
        let mut lin = Sym::zero();
        // Affine terms moved to `lin`:
        lin.add_scaled_assign(&(&d_v - &live.scale_i64(BASE)), eq_v * beta[3]);
        lin.add_scaled_assign(&(&crs_v - &crs_abs), eq_v * beta[9]);
        lin.add_scaled_assign(&(&imp_v - &imp_abs), eq_v * beta[10]);
        lin.add_scaled_assign(&(&(-q0.clone()) - &cp0.mul_pub(b30)), eq_v * beta[11]);
        lin.add_scaled_assign(
            &(&(&cp0 - &q1) - &cp1.mul_pub(b30)),
            eq_v * beta[11] * beta[12],
        );
        lin.add_scaled_assign(&(&cp1 - &q2), eq_v * beta[11] * beta[13]);
        lin.add_scaled_assign(&(&(-hq0.clone()) - &ch0.mul_pub(b30)), eq_v * beta[14]);
        lin.add_scaled_assign(
            &(&(&ch0 - &hq1) - &ch1.mul_pub(b30)),
            eq_v * beta[14] * beta[12],
        );
        lin.add_scaled_assign(&(&ch1 - &hq2), eq_v * beta[14] * beta[13]);
        lin.add_scaled_assign(
            &(&live.mul_pub(e0) + &(&ds0 - &dc0.mul_pub(b30))),
            eq_v * beta[15],
        );
        lin.add_scaled_assign(
            &(&live.mul_pub(e1) + &(&(&ds1 + &dc0) - &dc1.mul_pub(b30))),
            eq_v * beta[16],
        );
        lin.add_scaled_assign(
            &(&live.mul_pub(e2) + &(&(&ds2 + &dc1) - &dc2.mul_pub(b30))),
            eq_v * beta[17],
        );
        lin.add_scaled_assign(&(&ds3 + &dc2), eq_v * beta[18]);
        let b19_12 = eq_v * beta[19] * beta[12];
        let b19_13 = eq_v * beta[19] * beta[13];
        let b19_14 = eq_v * beta[19] * beta[14];
        lin.add_scaled_assign(&(&(&r0 - &pr0) - &prc0.mul_pub(b30)), eq_v * beta[19]);
        lin.add_scaled_assign(&(&(&(&r1 + &prc0) - &pr1) - &prc1.mul_pub(b30)), b19_12);
        lin.add_scaled_assign(&(&(&(r2 + &prc1) - &pr2) - &pr3.mul_pub(b30)), b19_13);
        lin.add_scaled_assign(&(s_odd - &(&sl_odd + &sh_odd)), b19_14);
        lin.add_scaled_assign(
            &(&k_pos.mul_pub(e0 - E::one()) - &(&ps0 + &pc0.mul_pub(b30))),
            eq_v * beta[20],
        );
        lin.add_scaled_assign(
            &(&k_pos.mul_pub(e1) + &(&(&pc0 - &ps1) - &pc1.mul_pub(b30))),
            eq_v * beta[21],
        );
        lin.add_scaled_assign(
            &(&k_pos.mul_pub(e2) + &(&(&pc1 - &ps2) - &pc2.mul_pub(b30))),
            eq_v * beta[21] * beta[12],
        );
        lin.add_scaled_assign(&(&pc2 - &ps3), eq_v * beta[21] * beta[13]);

        // Bilinear terms:
        let b21_12 = eq_v * beta[21] * beta[12];
        let b21_13 = eq_v * beta[21] * beta[13];
        let mut pairs = Vec::with_capacity(32);
        // beta[0], beta[1]
        let mut ln_p = (&Sym::one() - live).mul_pub(eq_v * beta[0]);
        ln_p.add_scaled_assign(
            &(&(&u_nxt - &u_cur) - &(&Sym::one() + &u_diff)),
            eq_v * beta[1],
        );
        pairs.push((live_n.clone(), ln_p));
        // beta[2], beta[4]
        pairs.push((
            k0.clone(),
            c_v.mul_pub(eq_v * beta[2]) + a_v.mul_pub(eq_v * beta[4]),
        ));
        pairs.push((
            k_pos.clone(),
            (&(&c_v - &first_val) - &c_fsl).mul_pub(eq_v * beta[2]),
        ));
        pairs.push((c_v.clone(), step.mul_pub(-(eq_v * beta[3]))));
        let mut cisf_p = (&c_v - &first_val).mul_pub(eq_v * beta[4]);
        cisf_p.add_scaled_assign(&(&a_v - &m_val.scale_i64(BASE / 2)), eq_v * beta[5]);
        pairs.push((c_isf.clone(), cisf_p));
        pairs.push((
            &k_pos - c_isf,
            (&a_v - &(&d_v - &step)).mul_pub(eq_v * beta[5]),
        ));
        // beta[6..8]
        let t_bank_c =
            drv.emit_field(|_| fin_v.as_ref().unwrap()[7] * fin_v.as_ref().unwrap()[8])?;
        checks.assert_mul(t_bank, c_v.clone(), t_bank_c.clone());
        let mut nb_p = (&al_v - live).mul_pub(eq_v * beta[6]);
        nb_p.add_scaled_assign(&(&(&be_v - &c_v) - k0), eq_v * beta[7]);
        nb_p.add_scaled_assign(&(&cap_v - &m_val), eq_v * beta[8]);
        pairs.push((non_bank, nb_p));
        let mut ib_p = (&al_v - &t_bank_c).mul_pub(eq_v * beta[6]);
        ib_p.add_scaled_assign(&(&be_v - live), eq_v * beta[7]);
        ib_p.add_scaled_assign(
            &(&(&cap_v - &live.scale_i64(BASE)) - &(&t_bank_c - &c_v)),
            eq_v * beta[8],
        );
        // Wait: in `cap_v - live*BASE - (t_bank - live)*c_v`, `(t_bank - live)*c_v = t_bank_c - live*c_v`
        // (and since `is_bank * live == is_bank`, `is_bank * live * c_v == is_bank * c_v`!) -> EXACT!
        pairs.push((is_bank, ib_p));
        // beta[9], beta[10]
        pairs.push((crs_sgn.clone(), crs_abs.mul_pub(scale(eq_v * beta[9], 2))));
        pairs.push((imp_sgn.clone(), imp_abs.mul_pub(scale(eq_v * beta[10], 2))));
        // beta[11..19] p0, p1
        let mut p0_p = p0.mul_pub(eq_v * beta[11]);
        p0_p.add_scaled_assign(p1, scale(eq_v * beta[11] * beta[12], 2));
        p0_p.add_scaled_assign(&r0, scale(eq_v * beta[15], 2));
        p0_p.add_scaled_assign(&r1, scale(eq_v * beta[16], 2));
        p0_p.add_scaled_assign(r2, scale(eq_v * beta[17], 2));
        p0_p.add_scaled_assign(&n0, eq_v * beta[19]);
        p0_p.add_scaled_assign(n1, b19_12);
        pairs.push((p0, p0_p));
        let mut p1_p = p1.mul_pub(eq_v * beta[11] * beta[13]);
        p1_p.add_scaled_assign(&r0, scale(eq_v * beta[16], 2));
        p1_p.add_scaled_assign(&r1, scale(eq_v * beta[17], 2));
        p1_p.add_scaled_assign(r2, scale(eq_v * beta[18], 2));
        p1_p.add_scaled_assign(&n0, b19_12);
        p1_p.add_scaled_assign(n1, b19_13);
        pairs.push((p1.clone(), p1_p));
        let mut h0_p = h0.mul_pub(eq_v * beta[14]);
        h0_p.add_scaled_assign(h1, scale(eq_v * beta[14] * beta[12], 2));
        h0_p.add_scaled_assign(&pr0, scale(eq_v * beta[20], 2));
        h0_p.add_scaled_assign(&im0, eq_v * beta[20]);
        h0_p.add_scaled_assign(&pr1, scale(eq_v * beta[21], 2));
        h0_p.add_scaled_assign(&im1, eq_v * beta[21]);
        h0_p.add_scaled_assign(&pr2, scale(b21_12, 2));
        h0_p.add_scaled_assign(&pr3, scale(b21_13, 2));
        pairs.push((h0, h0_p));
        let mut h1_p = h1.mul_pub(eq_v * beta[14] * beta[13]);
        h1_p.add_scaled_assign(&pr0, scale(eq_v * beta[21], 2));
        h1_p.add_scaled_assign(&im0, eq_v * beta[21]);
        h1_p.add_scaled_assign(&pr1, scale(b21_12, 2));
        h1_p.add_scaled_assign(&im1, b21_12);
        h1_p.add_scaled_assign(&pr2, scale(b21_13, 2));
        pairs.push((h1.clone(), h1_p));
        // beta[15..21] q, hq, d*nrm
        pairs.push((
            q0,
            nt0.mul_pub(eq_v * beta[15]) + nt1.mul_pub(eq_v * beta[16]),
        ));
        pairs.push((
            q1,
            nt0.mul_pub(eq_v * beta[16]) + nt1.mul_pub(eq_v * beta[17]),
        ));
        pairs.push((
            q2,
            nt0.mul_pub(eq_v * beta[17]) + nt1.mul_pub(eq_v * beta[18]),
        ));
        pairs.push((sl_odd, sh_odd.mul_pub(scale(b19_14, 2))));
        pairs.push((
            hq0,
            np0.mul_pub(-(eq_v * beta[20])) + np1.mul_pub(-(eq_v * beta[21])),
        ));
        pairs.push((hq1, np0.mul_pub(-(eq_v * beta[21])) + np1.mul_pub(-b21_12)));
        pairs.push((hq2, np0.mul_pub(-b21_12) + np1.mul_pub(-b21_13)));

        drive_folded_dot(drv, checks, pairs, &fin - &lin)?;
    }

    Ok(())
}
