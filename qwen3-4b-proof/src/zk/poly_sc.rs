//! Generic low-degree masked sumcheck primitives (`d in 2..=6`), secret binary-power
//! gadgets, and the unified 22-var `C_adv` batch-opening sumcheck (`AdvBatchOpener`).
//!
//! Every univariate round polynomial `g(X)` of degree `d` is transmitted by its `d`
//! evaluations `[g(0), g(2), g(3), ..., g(d)]` (`g(1) = goal - g(0)` is implied!).
//! Lagrange interpolation at random challenge `r in E` is purely affine in `goal` and
//! the `d` masked evaluations, so `sym_eval_univariate_deg` allocates ZERO auxiliary pads.

use crate::wire::{dot, eq, eq_at, num};
use crate::zk::sym::{AppCheckCollector, Sym};
use crate::zk::ZkMaskedIo;
use jolt_field::{Field, One, Zero};
use jolt_zk::masking::ZkError;
use qwen3_akita::E;
use rayon::prelude::*;

/// Exact Lagrange weights `L_0(r), L_1(r), ..., L_d(r)` for nodes `0, 1, ..., d` evaluated at `r`.
/// For `k in 0..=d`, `L_k(r) = prod_{j != k} (r - j) / (k - j)`.
pub fn lagrange_nodes_weights(d: usize, r: E) -> Vec<E> {
    assert!((1..=8).contains(&d));
    let nodes: Vec<E> = (0..=d).map(|k| num(k as i64)).collect();
    let mut w = Vec::with_capacity(d + 1);
    for k in 0..=d {
        let mut numer = E::one();
        let mut denom = E::one();
        for j in 0..=d {
            if j != k {
                numer *= r - nodes[j];
                denom *= nodes[k] - nodes[j];
            }
        }
        w.push(numer * denom.inverse().expect("distinct integer nodes"));
    }
    w
}

/// Evaluate a degree-`d` univariate polynomial given `goal = g(0) + g(1)` and the `d` masked
/// evaluations `evals = [g(0), g(2), g(3), ..., g(d)]` at public challenge `r`.
pub fn eval_univariate_deg(goal: E, evals: &[E], r: E) -> E {
    let d = evals.len();
    let w = lagrange_nodes_weights(d, r);
    // g(1) = goal - g(0)
    let mut out = w[0] * evals[0] + w[1] * (goal - evals[0]);
    for k in 2..=d {
        out += w[k] * evals[k - 1];
    }
    out
}

/// Symbolic version of [`eval_univariate_deg`]: purely affine in `goal` and `evals[0..d]`.
pub fn sym_eval_univariate_deg(goal: &Sym, evals: &[Sym], r: E) -> Sym {
    let d = evals.len();
    let w = lagrange_nodes_weights(d, r);
    let mut out = goal.mul_pub(w[1]);
    out.add_scaled_assign(&evals[0], w[0] - w[1]);
    for k in 2..=d {
        out.add_scaled_assign(&evals[k - 1], w[k]);
    }
    out
}

/// Replay `bits` rounds of a generic degree-`d` masked sumcheck on `io`, returning `(point, final_claim)`.
pub fn sym_reduce_deg<Io: ZkMaskedIo>(
    io: &mut Io,
    mut goal: Sym,
    bits: usize,
    degree: usize,
) -> Result<(Vec<E>, Sym), ZkError> {
    let mut point = Vec::with_capacity(bits);
    let mut msg = Vec::with_capacity(degree);
    for _ in 0..bits {
        msg.clear();
        for _ in 0..degree {
            msg.push(io.next_masked()?);
        }
        let r = io.draw_coin();
        point.push(r);
        goal = sym_eval_univariate_deg(&goal, &msg, r);
    }
    Ok((point, goal))
}

/// Generic prover for a `bits`-round degree-`d` multilinear sumcheck over `M` tables
/// `polys[0..M]` (each length `2^bits`), where `eval_point(vals_at_k)` evaluates the
/// degree-`d` integrand at one point `k in {0, 2, 3, ..., d}` (given slice `vals` of length `M`).
///
/// Mutates `polys` in place (folding down to length 1), emits `bits * d` clear field messages
/// via `emit_round(evals)` which returns the verifier challenge `r`, and returns
/// `(point, final_evals: Vec<E>)` where `final_evals[m] = polys[m](point)`.
pub fn prove_generic_sumcheck<FVal, FDraw>(
    bits: usize,
    degree: usize,
    polys: &mut [Vec<E>],
    eval_integrand: FVal,
    mut draw_round: FDraw,
) -> (Vec<E>, Vec<E>)
where
    FVal: Fn(&[E]) -> E + Sync,
    FDraw: FnMut(&[E]) -> E,
{
    let n_polys = polys.len();
    let mut cur = 1usize << bits;
    for p in polys.iter() {
        assert_eq!(p.len(), cur);
    }
    let mut point = Vec::with_capacity(bits);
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
                        // k = 0 -> slot 0
                        for m in 0..n_polys {
                            let a = polys[m][2 * i];
                            let b = polys[m][2 * i + 1];
                            buf[m] = a;
                            step[m] = b - a;
                        }
                        acc[0] += eval_integrand(&buf);
                        if degree >= 2 {
                            // Jump to k = 2: a + 2*(b - a) = b + step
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
        let r = draw_round(&round_evals);
        point.push(r);
        if half >= 4096 {
            for p in polys.iter_mut() {
                let next: Vec<E> = p[..cur]
                    .par_chunks_exact(2)
                    .map(|pair| pair[0] + (pair[1] - pair[0]) * r)
                    .collect();
                p[..half].copy_from_slice(&next);
            }
        } else if n_polys >= 8 && half >= 16 {
            polys.par_iter_mut().for_each(|p| {
                for i in 0..half {
                    p[i] = p[2 * i] + (p[2 * i + 1] - p[2 * i]) * r;
                }
            });
        } else {
            for p in polys.iter_mut() {
                for i in 0..half {
                    p[i] = p[2 * i] + (p[2 * i + 1] - p[2 * i]) * r;
                }
            }
        }
        cur = half;
    }
    let finals: Vec<E> = polys.iter().map(|p| p[0]).collect();
    (point, finals)
}

/// Prover helper: compute clear binary-power intermediate products `p_1, ..., p_{n-1}` for
/// `base^k = prod_{b=0}^{n-1} (1 + bit_b * (base^{2^b} - 1))`.
/// Returns `(intermediates: Vec<E> of len n-1, final_val: E)`.
pub fn prove_binary_pow(base: E, k: u64, n_bits: usize) -> (Vec<E>, E) {
    assert!(n_bits >= 2);
    let mut r_pow = base;
    let mut cur = if (k & 1) != 0 { r_pow } else { E::one() };
    let mut mids = Vec::with_capacity(n_bits - 1);
    for b in 1..n_bits {
        r_pow = r_pow * r_pow;
        let factor = if ((k >> b) & 1) != 0 { r_pow } else { E::one() };
        cur *= factor;
        mids.push(cur);
    }
    (mids, cur)
}

/// Symbolic verifier gadget for `base^k` from `n_bits` secret Boolean `MaskedOperand`s `bits[0..n_bits]`:
/// consumes `n_bits - 1` masked intermediate products from `io`, checks `n_bits - 1` products
/// (allocating ZERO auxiliary pads because `bits[0]` and every `p_{b-1}` is a `MaskedOperand`!),
/// and returns `Sym` representing `base^k`.
pub fn sym_binary_pow<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    base: E,
    bits: &[Sym],
) -> Result<Sym, ZkError> {
    let n = bits.len();
    assert!(n >= 2);
    let mut r_pow = base;
    // p_0 = 1 + bits[0] * (r_pow - 1)
    let mut p_0_factor = bits[0].mul_pub(r_pow - E::one());
    p_0_factor += Sym::one();

    // First mul: p_1 = p_0 * (1 + bits[1] * (r_pow^2 - 1))
    // Rewrite so `bits[1]` is the MaskedOperand:
    //   bits[1] * (p_0 * (r1 - 1)) == p_1 - p_0  (ZERO aux slots!)
    r_pow = r_pow * r_pow;
    let mut cur = io.next_masked()?;
    let rhs1 = &cur - &p_0_factor;
    checks.assert_mul(bits[1].clone(), p_0_factor.mul_pub(r_pow - E::one()), rhs1);

    // Remaining muls `b = 2..n`: `cur` is ALREADY a MaskedOperand -> ZERO aux slots!
    for bit in &bits[2..] {
        r_pow = r_pow * r_pow;
        let next = io.next_masked()?;
        let mut factor = bit.mul_pub(r_pow - E::one());
        factor += Sym::one();
        checks.assert_mul(cur, factor, next.clone());
        cur = next;
    }
    Ok(cur)
}

/// Batched Booleanity check on a slice of `MaskedOperand` bits committed BEFORE drawing coins:
/// draws `bits.len()` independent coins and checks `sum_i beta_i * b_i * (b_i - 1) == 0`
/// in ONE single `ProductRow` (0 aux slots, soundness error <= 1 / |E| < 2^-127).
pub fn sym_assert_bits_boolean<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    bits: &[Sym],
) {
    if bits.is_empty() {
        return;
    }
    let pairs: Vec<(Sym, Sym)> = bits
        .iter()
        .map(|b| {
            let beta = io.draw_coin();
            (b.clone(), (b - &Sym::one()).mul_pub(beta))
        })
        .collect();
    checks.assert_sum_of_products(pairs, Sym::zero());
}

// ============================================================================
// Unified 22-var `C_adv` Batch-Opening Sumcheck (`AdvBatchOpener`)
// ============================================================================

/// Sub-table addressing mode inside `C_adv` (`vars = 22`, `2^22 = 4,194,304` `i16` entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvRegion {
    /// Full 22-var table (e.g., global Booleanity point `p_bool in E^22`).
    Full22,
    /// Sub-table 0 (`blk = 0`, `pt[20..22] = (0,0)`): `row: 0..10` (`1024`), `col: 10..20` (`1024`).
    Sub0,
    /// Sub-table 1 (`blk = 1`, `pt[20..22] = (1,0)`): `row: 0..12` (`4096`), `col: 12..20` (`256`).
    Sub1,
    /// Sub-table 2 (`blk = 2`, `pt[20..22] = (0,1)`): `row: 0..12` (`4096`), `col: 12..20` (`256`).
    Sub2,
    /// Sub-table 3a (`blk = 3`, `pt[19..22] = (0,1,1)`): `row: 0..8` (`256`), `col: 8..19` (`2048`).
    Sub3a,
    /// Sub-table 3b (`blk = 3`, `pt[18..22] = (0,1,1,1)`): `row: 0..7` (`128`), `col: 7..18` (`2048`).
    Sub3b,
}

/// Exact `O(b)` multilinear evaluation of `inc(r, p) = sum_{i=0}^{2^b - 2} eq(r, i) * eq(p, i + 1)`:
/// matches `j = i + 1` in binary (`r[0..k]=1, p[0..k]=0, r[k]=0, p[k]=1, r[k+1..]=p[k+1..]`).
pub fn eq_plus_one(r: &[E], p: &[E]) -> E {
    let b = r.len();
    assert_eq!(p.len(), b);
    let mut suffix = vec![E::one(); b + 1];
    for i in (0..b).rev() {
        suffix[i] = suffix[i + 1] * ((E::one() - r[i]) * (E::one() - p[i]) + r[i] * p[i]);
    }
    let mut prefix = E::one();
    let mut acc = E::zero();
    for k in 0..b {
        acc += prefix * (E::one() - r[k]) * p[k] * suffix[k + 1];
        prefix *= r[k] * (E::one() - p[k]);
    }
    acc
}

/// One evaluation claim on `C_adv`:
/// asserts `sum_{col} col_weights[col] * C_adv_region(row_pt, col) == claim`
/// (or on shifted row `col[i + 1]` when `shifted_row` is true!).
#[derive(Clone, Debug)]
pub struct AdvOpeningClaim {
    pub region: AdvRegion,
    pub row_pt: Vec<E>,
    pub shifted_row: bool,
    /// Sparse `(col_idx, weight)` list (empty for `Full22`, where `row_pt.len() == 22`).
    pub cols: Vec<(usize, E)>,
    pub claim: Sym,
}

impl AdvOpeningClaim {
    /// Evaluate this claim's public weight polynomial `W_i(p_adv)` at a 22-var point `p_adv`
    /// in `O(cols.len())` time (zero `2^22` allocation on verifier!).
    pub fn eval_weight_at(&self, p_adv: &[E], eq_cache: &AdvEqCache) -> E {
        assert_eq!(p_adv.len(), 22);
        let row_w = |p_row: &[E]| {
            if self.shifted_row {
                eq_plus_one(&self.row_pt, p_row)
            } else {
                eq_at(&self.row_pt, p_row)
            }
        };
        match self.region {
            AdvRegion::Full22 => eq_at(&self.row_pt, p_adv),
            AdvRegion::Sub0 => {
                let b = (E::one() - p_adv[20]) * (E::one() - p_adv[21]);
                let r = row_w(&p_adv[..10]);
                let mut c = E::zero();
                for &(col, w) in &self.cols {
                    c += w * eq_cache.sub0_col[col];
                }
                b * r * c
            }
            AdvRegion::Sub1 => {
                let b = p_adv[20] * (E::one() - p_adv[21]);
                let r = row_w(&p_adv[..12]);
                let mut c = E::zero();
                for &(col, w) in &self.cols {
                    c += w * eq_cache.sub12_col[col];
                }
                b * r * c
            }
            AdvRegion::Sub2 => {
                let b = (E::one() - p_adv[20]) * p_adv[21];
                let r = row_w(&p_adv[..12]);
                let mut c = E::zero();
                for &(col, w) in &self.cols {
                    c += w * eq_cache.sub12_col[col];
                }
                b * r * c
            }
            AdvRegion::Sub3a => {
                let b = (E::one() - p_adv[19]) * p_adv[20] * p_adv[21];
                let r = row_w(&p_adv[..8]);
                let mut c = E::zero();
                for &(col, w) in &self.cols {
                    c += w * eq_cache.sub3a_col[col];
                }
                b * r * c
            }
            AdvRegion::Sub3b => {
                let b = (E::one() - p_adv[18]) * p_adv[19] * p_adv[20] * p_adv[21];
                let r = row_w(&p_adv[..7]);
                let mut c = E::zero();
                for &(col, w) in &self.cols {
                    c += w * eq_cache.sub3b_col[col];
                }
                b * r * c
            }
        }
    }

    /// Accumulate `beta * W_i(x)` into the prover's length-`2^22` weight vector `w_full`.
    pub fn add_to_weight_table(&self, beta: E, w_full: &mut [E]) {
        assert_eq!(w_full.len(), 1 << 22);
        let make_rw = |pt: &[E]| -> Vec<E> {
            let mut rw = eq(pt);
            if self.shifted_row {
                let n = rw.len();
                let mut shifted = vec![E::zero(); n];
                shifted[1..].copy_from_slice(&rw[..n - 1]);
                rw = shifted;
            }
            rw
        };
        match self.region {
            AdvRegion::Full22 => {
                let lo = eq(&self.row_pt[..11]);
                let hi = eq(&self.row_pt[11..]);
                w_full
                    .par_chunks_exact_mut(1 << 11)
                    .zip(hi.par_iter())
                    .for_each(|(chunk, &wh)| {
                        let s = beta * wh;
                        for (dst, &wl) in chunk.iter_mut().zip(&lo) {
                            *dst += s * wl;
                        }
                    });
            }
            AdvRegion::Sub0 => {
                let rw = make_rw(&self.row_pt);
                let base = 0usize;
                for &(col, cw) in &self.cols {
                    let s = beta * cw;
                    let off = base + (col << 10);
                    for (dst, &r) in w_full[off..off + 1024].iter_mut().zip(&rw) {
                        *dst += s * r;
                    }
                }
            }
            AdvRegion::Sub1 => {
                let rw = make_rw(&self.row_pt);
                let base = 1usize << 20;
                for &(col, cw) in &self.cols {
                    let s = beta * cw;
                    let off = base + (col << 12);
                    for (dst, &r) in w_full[off..off + 4096].iter_mut().zip(&rw) {
                        *dst += s * r;
                    }
                }
            }
            AdvRegion::Sub2 => {
                let rw = make_rw(&self.row_pt);
                let base = 2usize << 20;
                for &(col, cw) in &self.cols {
                    let s = beta * cw;
                    let off = base + (col << 12);
                    for (dst, &r) in w_full[off..off + 4096].iter_mut().zip(&rw) {
                        *dst += s * r;
                    }
                }
            }
            AdvRegion::Sub3a => {
                let rw = make_rw(&self.row_pt);
                let base = 3usize << 20;
                for &(col, cw) in &self.cols {
                    let s = beta * cw;
                    let off = base + (col << 8);
                    for (dst, &r) in w_full[off..off + 256].iter_mut().zip(&rw) {
                        *dst += s * r;
                    }
                }
            }
            AdvRegion::Sub3b => {
                let rw = make_rw(&self.row_pt);
                let base = (3usize << 20) + (1usize << 19);
                for &(col, cw) in &self.cols {
                    let s = beta * cw;
                    let off = base + (col << 7);
                    for (dst, &r) in w_full[off..off + 128].iter_mut().zip(&rw) {
                        *dst += s * r;
                    }
                }
            }
        }
    }
}

/// Precomputed `eq` tables for the column coordinate slices of `p_adv` (`O(2^11)` total).
pub struct AdvEqCache {
    pub sub0_col: Vec<E>,
    pub sub12_col: Vec<E>,
    pub sub3a_col: Vec<E>,
    pub sub3b_col: Vec<E>,
}

impl AdvEqCache {
    pub fn new(p_adv: &[E]) -> Self {
        assert_eq!(p_adv.len(), 22);
        Self {
            sub0_col: eq(&p_adv[10..20]),
            sub12_col: eq(&p_adv[12..20]),
            sub3a_col: eq(&p_adv[8..19]),
            sub3b_col: eq(&p_adv[7..18]),
        }
    }
}

/// Collector that folds arbitrarily many opening claims on `C_adv` into ONE 22-var
/// Akita evaluation claim `(p_adv, adv_eval)` via a 22-round degree-2 sumcheck.
#[derive(Default)]
pub struct AdvBatchOpener {
    pub claims: Vec<AdvOpeningClaim>,
}

impl AdvBatchOpener {
    pub fn new() -> Self {
        Self { claims: Vec::new() }
    }

    pub fn push_full(&mut self, pt: Vec<E>, claim: Sym) {
        assert_eq!(pt.len(), 22);
        self.claims.push(AdvOpeningClaim {
            region: AdvRegion::Full22,
            row_pt: pt,
            shifted_row: false,
            cols: Vec::new(),
            claim,
        });
    }

    /// Push a batch of column evaluations `(col_idx, sym_val)` at the SAME `row_pt` in `region`,
    /// combining them with random coins `alpha` drawn from `io` into ONE `AdvOpeningClaim`.
    pub fn push_row_columns<Io: ZkMaskedIo>(
        &mut self,
        io: &mut Io,
        region: AdvRegion,
        row_pt: Vec<E>,
        col_evals: &[(usize, Sym)],
    ) {
        if col_evals.is_empty() {
            return;
        }
        let mut cols = Vec::with_capacity(col_evals.len());
        let mut combined = Sym::zero();
        for (col_idx, sym) in col_evals {
            let w = io.draw_coin();
            cols.push((*col_idx, w));
            combined.add_scaled_assign(sym, w);
        }
        self.claims.push(AdvOpeningClaim {
            region,
            row_pt,
            shifted_row: false,
            cols,
            claim: combined,
        });
    }

    /// Push a single linear combination of columns at `row_pt` in `region` directly.
    pub fn push_linear(
        &mut self,
        region: AdvRegion,
        row_pt: Vec<E>,
        cols: Vec<(usize, E)>,
        claim: Sym,
    ) {
        self.claims.push(AdvOpeningClaim {
            region,
            row_pt,
            shifted_row: false,
            cols,
            claim,
        });
    }

    /// Push a single linear combination of shifted columns `col[i + 1]` at `row_pt` in `region`.
    pub fn push_shifted_linear(
        &mut self,
        region: AdvRegion,
        row_pt: Vec<E>,
        cols: Vec<(usize, E)>,
        claim: Sym,
    ) {
        self.claims.push(AdvOpeningClaim {
            region,
            row_pt,
            shifted_row: true,
            cols,
            claim,
        });
    }

    /// Prover: run the 22-round degree-2 batch-opening sumcheck on `c_adv_i16[0..2^22]`
    /// against `betas` (one per claim). Emits `44` clear sumcheck fields + `1` `adv_eval`
    /// via `draw_round`, returning `(p_adv, adv_eval)`.
    pub fn prove_batch<FDraw>(
        &self,
        c_adv_i16: &[i16],
        betas: &[E],
        mut draw_round: FDraw,
    ) -> (Vec<E>, E)
    where
        FDraw: FnMut(&[E]) -> E,
    {
        assert_eq!(c_adv_i16.len(), 1 << 22);
        assert_eq!(betas.len(), self.claims.len());
        let mut w_full = vec![E::zero(); 1 << 22];
        for (claim, &beta) in self.claims.iter().zip(betas) {
            claim.add_to_weight_table(beta, &mut w_full);
        }
        let mut a_full: Vec<E> = c_adv_i16
            .par_iter()
            .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
            .collect();
        let mut cur = 1usize << 22;
        let mut pt = Vec::with_capacity(22);
        for _ in 0..22 {
            let half = cur / 2;
            let [g0, g2] = if half >= 512 {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || [E::zero(); 2],
                        |mut acc, i| {
                            let (a0, a1) = (a_full[2 * i], a_full[2 * i + 1]);
                            if a0.is_zero() && a1.is_zero() {
                                return acc;
                            }
                            let (w0, w1) = (w_full[2 * i], w_full[2 * i + 1]);
                            if !a0.is_zero() {
                                acc[0] += w0 * a0;
                            }
                            let w2 = w1 + w1 - w0;
                            let a2 = a1 + a1 - a0;
                            acc[1] += w2 * a2;
                            acc
                        },
                    )
                    .reduce(|| [E::zero(); 2], |x, y| [x[0] + y[0], x[1] + y[1]])
            } else {
                let mut acc = [E::zero(); 2];
                for i in 0..half {
                    let (a0, a1) = (a_full[2 * i], a_full[2 * i + 1]);
                    if a0.is_zero() && a1.is_zero() {
                        continue;
                    }
                    let (w0, w1) = (w_full[2 * i], w_full[2 * i + 1]);
                    if !a0.is_zero() {
                        acc[0] += w0 * a0;
                    }
                    let w2 = w1 + w1 - w0;
                    let a2 = a1 + a1 - a0;
                    acc[1] += w2 * a2;
                }
                acc
            };
            let r = draw_round(&[g0, g2]);
            pt.push(r);
            if half >= 2048 {
                let next_w: Vec<E> = w_full[..cur]
                    .par_chunks_exact(2)
                    .map(|p| p[0] + (p[1] - p[0]) * r)
                    .collect();
                let next_a: Vec<E> = a_full[..cur]
                    .par_chunks_exact(2)
                    .map(|p| p[0] + (p[1] - p[0]) * r)
                    .collect();
                w_full[..half].copy_from_slice(&next_w);
                a_full[..half].copy_from_slice(&next_a);
            } else {
                for i in 0..half {
                    w_full[i] = w_full[2 * i] + (w_full[2 * i + 1] - w_full[2 * i]) * r;
                    a_full[i] = a_full[2 * i] + (a_full[2 * i + 1] - a_full[2 * i]) * r;
                }
            }
            cur = half;
        }
        (pt, a_full[0])
    }

    /// Symbolic verifier: replay the 22-round degree-2 batch-opening sumcheck on `io`,
    /// check `final_claim == W_pub(p_adv) * adv_eval` (purely affine, 0 aux slots!),
    /// and return `(p_adv, adv_eval)` for Akita Group 2 (`C_adv`).
    pub fn replay_batch<Io: ZkMaskedIo>(
        &self,
        io: &mut Io,
        checks: &mut AppCheckCollector,
    ) -> Result<(Vec<E>, Sym), ZkError> {
        let mut betas = Vec::with_capacity(self.claims.len());
        let mut goal = Sym::zero();
        for c in &self.claims {
            let b = io.draw_coin();
            betas.push(b);
            goal.add_scaled_assign(&c.claim, b);
        }
        let (p_adv, final_claim) = sym_reduce_deg(io, goal, 22, 2)?;
        let adv_eval = io.next_masked()?;
        let cache = AdvEqCache::new(&p_adv);
        let mut w_pub = E::zero();
        for (c, &b) in self.claims.iter().zip(&betas) {
            w_pub += b * c.eval_weight_at(&p_adv, &cache);
        }
        checks.assert_eq(&final_claim, &adv_eval.mul_pub(w_pub));
        Ok((p_adv, adv_eval))
    }
}

/// Evaluate a committed column table against precomputed `eq(row_pt)` weights `w`.
#[inline]
pub fn eval_sub_col_with_eq(
    c_adv: &[i16],
    region: AdvRegion,
    col: usize,
    w: &[E],
    shifted: bool,
) -> E {
    let slice = match region {
        AdvRegion::Sub0 => {
            let off = col << 10;
            &c_adv[off..off + 1024]
        }
        AdvRegion::Sub1 => {
            let off = (1 << 20) + (col << 12);
            &c_adv[off..off + 4096]
        }
        AdvRegion::Sub2 => {
            let off = (2 << 20) + (col << 12);
            &c_adv[off..off + 4096]
        }
        AdvRegion::Sub3a => {
            let off = (3 << 20) + (col << 8);
            &c_adv[off..off + 256]
        }
        AdvRegion::Sub3b => {
            let off = (3 << 20) + (1 << 19) + (col << 7);
            &c_adv[off..off + 128]
        }
        AdvRegion::Full22 => panic!("use eval_signed_mle for Full22"),
    };
    let mut acc = E::zero();
    if shifted {
        for i in 0..(slice.len() - 1) {
            let vi = slice[i + 1];
            if vi != 0 {
                acc += crate::wire::scale(w[i], i64::from(vi));
            }
        }
    } else {
        for (&wi, &vi) in w.iter().zip(slice) {
            if vi != 0 {
                acc += crate::wire::scale(wi, i64::from(vi));
            }
        }
    }
    acc
}

/// Helper: dot product of a public vector with a committed column table at `row_pt`.
pub fn eval_sub_col(c_adv: &[i16], region: AdvRegion, col: usize, row_pt: &[E]) -> E {
    let w = eq(row_pt);
    eval_sub_col_with_eq(c_adv, region, col, &w, false)
}

/// Extract a single column from `c_adv` as a `Vec<E>` for sumcheck proving.
pub fn extract_sub_col_e(c_adv: &[i16], region: AdvRegion, col: usize) -> Vec<E> {
    let slice = match region {
        AdvRegion::Sub0 => &c_adv[(col << 10)..(col << 10) + 1024],
        AdvRegion::Sub1 => &c_adv[(1 << 20) + (col << 12)..(1 << 20) + (col << 12) + 4096],
        AdvRegion::Sub2 => &c_adv[(2 << 20) + (col << 12)..(2 << 20) + (col << 12) + 4096],
        AdvRegion::Sub3a => &c_adv[(3 << 20) + (col << 8)..(3 << 20) + (col << 8) + 256],
        AdvRegion::Sub3b => {
            &c_adv[(3 << 20) + (1 << 19) + (col << 7)..(3 << 20) + (1 << 19) + (col << 7) + 128]
        }
        AdvRegion::Full22 => panic!("use Full22 directly"),
    };
    slice
        .iter()
        .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
        .collect()
}

/// Evaluate shifted column `col_next[i] = col[i + 1]` (0 at `N - 1`) at `row_pt`.
pub fn eval_sub_col_shifted(c_adv: &[i16], region: AdvRegion, col: usize, row_pt: &[E]) -> E {
    let slice = match region {
        AdvRegion::Sub0 => &c_adv[(col << 10)..(col << 10) + 1024],
        AdvRegion::Sub1 => &c_adv[(1 << 20) + (col << 12)..(1 << 20) + (col << 12) + 4096],
        AdvRegion::Sub2 => &c_adv[(2 << 20) + (col << 12)..(2 << 20) + (col << 12) + 4096],
        AdvRegion::Sub3a => &c_adv[(3 << 20) + (col << 8)..(3 << 20) + (col << 8) + 256],
        AdvRegion::Sub3b => {
            &c_adv[(3 << 20) + (1 << 19) + (col << 7)..(3 << 20) + (1 << 19) + (col << 7) + 128]
        }
        AdvRegion::Full22 => panic!("use eval_signed_mle for Full22"),
    };
    let w = eq(row_pt);
    let mut acc = E::zero();
    for i in 0..(slice.len() - 1) {
        let vi = slice[i + 1];
        if vi != 0 {
            acc += crate::wire::scale(w[i], i64::from(vi));
        }
    }
    acc
}

/// Extract shifted column `col_next[i] = col[i + 1]` (0 at `N - 1`) as `Vec<E>`.
pub fn extract_sub_col_shifted_e(c_adv: &[i16], region: AdvRegion, col: usize) -> Vec<E> {
    let v = extract_sub_col_e(c_adv, region, col);
    let n = v.len();
    let mut out = vec![E::zero(); n];
    out[..n - 1].copy_from_slice(&v[1..]);
    out
}

/// Helper: dot product of two equal-length `E` slices.
pub fn dot_e(a: &[E], b: &[E]) -> E {
    dot(a, b)
}
