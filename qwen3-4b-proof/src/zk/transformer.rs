//! Full 36-layer Qwen3-4B transformer symbolic Whiteout IOP over `Q64Ext2Profile`.
//!
//! Lifts all eight verifier stages of `crate::lib::lane` (`ranges`, `prefix`, `screen`,
//! `lookup`/`column`/`gkr`, `moments`, `matrix`, `rows`, `linear`) into symbolic affine
//! forms [`Sym`] over upfront committed Whiteout pads and lowers every nonlinear equation
//! into [`AppCheckCollector`] -> `ResidualRelation<E>`, with all four `lead::Advice` leaks
//! closed and wired directly into the transformer equations:
//!
//! - **Leak 1 (`ones[32]`):** `sym_ranges` drops the clear popcount product check and
//!   enforces Booleanity of the `CNT` bit-planes via `replay_eq_booleanity`, folding the
//!   evaluation claim directly into [`SymLinear`].
//! - **Leak 2 (`dirs`, `edits`, `jumps`):** `replay_private_edits_and_jumps` replaces
//!   cleartext `a.dirs`/`a.edits`/`d.jumps` with fixed-capacity padded private checks and
//!   masked correction claims fed into `sym_rows` and [`SymLinear`].
//! - **Leak 3 (`a.ids`):** `replay_emb_logup` replaces cleartext `o.input` in `sym_matrix`
//!   via `logical[0] * emb_logup.weighted_emb_sum` (all 297×5 = 1,485 embedding tiles lie in
//!   segment 0, `< SEG = 4096`), bound to statement commitment $C_{\mathrm{in}}$.
//! - **Leak 4 (`a.screens`, output tokens):** `replay_private_greedy_shortlist` and
//!   `replay_teacher_forcing_continuity` bind hidden output tokens to $C_{\mathrm{out}}$ and
//!   replace cleartext `a.screens` in `sym_screen`/`sym_matrix`/`SymLinear`.
//!
//! Furthermore, every secret scalar that enters `Linear`'s trace weights (`column.alpha[31]`,
//! `matrix.d`, `matrix.logical[0..4]`, and `d_log[0..4] = d * logical[0..4]`) is tracked as
//! an 11-scalar affine basis in [`SymLinear`], so `SymLinear::finish` computes 11 public
//! scalar evaluations at the 30-var sumcheck point and closes the entire 36-layer trace
//! opening with ONE bilinear `ProductRow`: `value * total_weight_sym == target`.

use crate::model::*;
use crate::ranges::mark;
use crate::wire::{dot, eq, eq_at, num, scale};
use crate::zk::sym::{
    sym_advance_gkr, sym_dot, sym_evaluate_sumcheck, sym_line, AppCheckCollector, Sym,
};
use crate::zk::zero_leak::{
    replay_emb_logup, replay_eq_booleanity, replay_private_edits_and_jumps,
    replay_private_greedy_shortlist, replay_teacher_forcing_continuity,
};
use crate::zk::{ZkAppGeometry, ZkAppReplayOutput, ZkMaskedIo};
use jolt_field::{Field, One, Ring, Zero};
use jolt_zk::masking::ZkError;
use qwen3_akita::E;
use rayon::prelude::*;

const M24: i64 = 1 << 24;
const EPS: i64 = (H as i64 * 4295) << 24;
const HALF: i64 = 9223372036854775779;
const ROWS_TERMS: usize = 32;
const NF: usize = 19 * L;
const SEG: usize = 4096;
const NQ: usize = L * 8;
const NY: usize = L * 40;

/// 11-scalar affine basis for `SymLinear` trace weights:
/// - `0`: public constant `1`
/// - `1`: `column.alpha[31]`
/// - `2`: `matrix.d`
/// - `3..7`: `matrix.logical[0..4]`
/// - `7..11`: `matrix.d_log[0..4] = d * logical[0..4]`
pub const LINEAR_BASIS_LEN: usize = 11;
const BASIS_CONST: usize = 0;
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

fn sym_reduce<Io: ZkMaskedIo>(
    io: &mut Io,
    mut goal: Sym,
    bits: usize,
    degree: usize,
) -> Result<(Vec<E>, Sym), ZkError> {
    let mut point = Vec::with_capacity(bits);
    for _ in 0..bits {
        let mut msg = [Sym::zero(), Sym::zero(), Sym::zero()];
        for slot in msg.iter_mut().take(degree) {
            *slot = io.next_masked()?;
        }
        let r = io.draw_coin();
        point.push(r);
        goal = sym_evaluate_sumcheck(&goal, &msg, r, degree);
    }
    Ok((point, goal))
}

// ============================================================================
// 1. Symbolic GKR (`gkr.rs` lifted to `Sym` with 0/0 pole guard)
// ============================================================================

pub struct SymEnd {
    pub x: Vec<E>,
    pub v: Sym,
}

pub struct SymMixedEnd {
    pub x: Vec<E>,
    pub difference: Sym,
    pub t: E,
}

fn sym_mix<const D: usize>(x: &[Sym; D], tag: E) -> Sym {
    if D == 1 {
        x[0].clone()
    } else {
        x[0].add_scaled(&x[1], tag)
    }
}

fn sym_siblings<const D: usize, Io: ZkMaskedIo>(io: &mut Io) -> Result<[[Sym; D]; 2], ZkError> {
    let mut out = [
        std::array::from_fn(|_| Sym::zero()),
        std::array::from_fn(|_| Sym::zero()),
    ];
    for side in &mut out {
        for slot in side.iter_mut() {
            *slot = io.next_masked()?;
        }
    }
    Ok(out)
}

/// Symbolic weighted-coordinate GKR layer matching `crate::gkr::weighted`.
/// Every `l[k]` is a fresh `MaskedOperand`, so `assert_mul`/`assert_sum_of_products`
/// allocates ZERO auxiliary pad slots.
pub fn sym_weighted<const D: usize, Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    point: &[E],
    inherited: [Sym; 2],
    tag: E,
    offset: E,
) -> Result<(Vec<E>, [[Sym; D]; 2]), ZkError> {
    if point.is_empty() {
        return Err(ZkError::InvalidRelation {
            reason: "weighted GKR depth must be nonzero",
        });
    }
    let z = io.next_masked()?;
    let t = io.draw_coin();
    let mut a = sym_line(&inherited[0], &inherited[1], t);
    a.add_scaled_assign(&z, t * (t - E::one()));
    let mut b = E::one();
    let mut next = Vec::with_capacity(point.len() + 1);
    next.push(t);
    for &x in &point[1..] {
        let u = io.next_masked()?;
        let z_round = io.next_masked()?;
        let r = io.draw_coin();
        (a, b) = sym_advance_gkr(x, r, &u, &z_round, &a, b);
        next.push(r);
    }
    let [l, r] = sym_siblings::<D, _>(io)?;
    if b.is_zero() {
        return Err(ZkError::InvalidRelation {
            reason: "weighted GKR denominator vanished",
        });
    }
    let rhs = &a - &Sym::constant(b * offset);
    if D == 1 {
        checks.assert_mul(l[0].clone(), r[0].mul_pub(b), rhs);
    } else {
        // mix(merge(l, r), tag) = l[0]*r[1] + l[1]*(r[0] + tag*r[1])
        let r_mix = r[0].add_scaled(&r[1], tag).mul_pub(b);
        checks.assert_sum_of_products(
            vec![(l[0].clone(), r[1].mul_pub(b)), (l[1].clone(), r_mix)],
            rhs,
        );
    }
    Ok((next, [l, r]))
}

fn sym_split_roots(roots: &[Sym], x: &[E]) -> [Sym; 2] {
    let mut pair = [Sym::zero(), Sym::zero()];
    for (p, w) in roots.as_chunks::<2>().0.iter().zip(eq(&x[1..])) {
        pair[0].add_scaled_assign(&p[0], w);
        pair[1].add_scaled_assign(&p[1], w);
    }
    pair
}

fn sym_walk<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    layers: usize,
    mut point: Vec<E>,
    mut endpoints: [Sym; 2],
) -> Result<(Vec<E>, [Sym; 2]), ZkError> {
    for _ in 0..layers {
        let (mut r, [[l], [h]]) =
            sym_weighted::<1, _>(io, checks, &point, endpoints, E::zero(), E::zero())?;
        r.insert(0, io.draw_coin());
        point = r;
        endpoints = [l, h];
    }
    Ok((point, endpoints))
}

/// Symbolic `gkr::range_tree`.
pub fn sym_range_tree<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    pole: E,
    bits: usize,
) -> Result<([Sym; 2], SymEnd), ZkError> {
    let roots = [io.next_masked()?, io.next_masked()?];
    let r = io.draw_coin();
    let (x, [l, h]) = sym_walk(io, checks, bits - 1, vec![r], roots.clone())?;
    let v = &Sym::constant(pole) - &sym_line(&l, &h, x[0]);
    Ok((roots, SymEnd { x, v }))
}

/// Symbolic `gkr::count_tree`.
pub fn sym_count_tree<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    width: usize,
) -> Result<(Vec<Sym>, SymEnd), ZkError> {
    let mut roots = Vec::with_capacity(64);
    for _ in 0..64 {
        roots.push(io.next_masked()?);
    }
    let q: Vec<E> = (0..6).map(|_| io.draw_coin()).collect();
    let ends = sym_split_roots(&roots, &q);
    let (x, [l, h]) = sym_walk(io, checks, width, q, ends)?;
    let v = sym_line(&l, &h, x[0]);
    Ok((roots, SymEnd { x, v }))
}

/// Symbolic `gkr::fraction_tree` with explicit `0/0` pole guard:
/// receives masked `root = [num, den]`, `inv_den`, and `total`, enforcing
/// `inv_den * den == 1` (so `den != 0` unconditionally) and `inv_den * num == total`.
pub fn sym_fraction_tree<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    pole: E,
    bits: usize,
) -> Result<(Sym, SymMixedEnd), ZkError> {
    if bits < 2 {
        return Err(ZkError::InvalidRelation {
            reason: "fraction tree depth must be >= 2",
        });
    }
    let root = [io.next_masked()?, io.next_masked()?];
    let inv_den = io.next_masked()?;
    let total = io.next_masked()?;
    checks.assert_mul(inv_den.clone(), root[1].clone(), Sym::one());
    checks.assert_mul(inv_den, root[0].clone(), total.clone());

    let first = io.draw_coin();
    let mut pair = sym_siblings::<2, _>(io)?;
    // mix(root, first) == mix(merge(pair[0], pair[1]), first)
    let r_mix = pair[1][0].add_scaled(&pair[1][1], first);
    checks.assert_sum_of_products(
        vec![
            (pair[0][0].clone(), pair[1][1].clone()),
            (pair[0][1].clone(), r_mix),
        ],
        sym_mix(&root, first),
    );
    let mut point = vec![io.draw_coin()];
    for _ in 1..bits - 1 {
        let tag = io.draw_coin();
        let inherited = [sym_mix(&pair[0], tag), sym_mix(&pair[1], tag)];
        (point, pair) = sym_weighted::<2, _>(io, checks, &point, inherited, tag, E::zero())?;
        point.insert(0, io.draw_coin());
    }
    let cross = [io.next_masked()?, io.next_masked()?];
    let t = io.draw_coin();
    let inherited: [Sym; 2] = std::array::from_fn(|j| {
        let mut s = pair[j][1].clone();
        s.add_scaled_assign(&pair[j][0], t);
        s.add_scaled_assign(&cross[j], t * t);
        s
    });
    let (mut x, [[l], [h]]) =
        sym_weighted::<1, _>(io, checks, &point, inherited, E::zero(), E::zero())?;
    x.insert(0, io.draw_coin());
    let difference = &Sym::constant(pole) - &sym_line(&l, &h, x[0]);
    Ok((total, SymMixedEnd { x, difference, t }))
}

/// Symbolic `ranges::combine(&v[..32])`: `x = 1; for u in v.rev(): x = x^2 * u`.
/// Each intermediate is a fresh `MaskedOperand` so ZERO auxiliary slots are needed.
pub fn sym_combine<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    v: &[Sym],
) -> Result<Sym, ZkError> {
    assert!(!v.is_empty());
    let mut iter = v.iter().rev();
    let mut cur = iter.next().unwrap().clone();
    for u in iter {
        let sq = io.next_masked()?;
        let next = io.next_masked()?;
        checks.assert_mul(cur.clone(), cur, sq.clone());
        checks.assert_mul(sq, u.clone(), next.clone());
        cur = next;
    }
    Ok(cur)
}

// ============================================================================
// 2. Symbolic `SymLinear` (`linear.rs` with 11-scalar affine weight basis)
// ============================================================================

struct SymGrid {
    time: Vec<E>,
    lane: Vec<E>,
    bias: [E; 4],
    terms: Vec<(usize, usize, [E; 4])>, // (basis_idx, plane, weights)
}

impl SymGrid {
    fn evaluate(&self, time: &[E], col: &[E], plane: &[E], out: &mut [E; LINEAR_BASIS_LEN]) {
        let mut tags = [[E::zero(); 4]; LINEAR_BASIS_LEN];
        let mut active_mask = 0u16;
        for &(basis, p, q) in &self.terms {
            active_mask |= 1u16 << basis;
            let pl = plane[p];
            for (t, x) in tags[basis].iter_mut().zip(q) {
                *t += pl * x;
            }
        }
        if active_mask == 0 {
            return;
        }
        let part: [E; 4] =
            std::array::from_fn(|i| dot(&self.lane[i * 128..][..128], &col[i * 128..][..128]));
        let dt = dot(&self.time, time);
        for (basis, tag) in tags.iter().enumerate() {
            if (active_mask & (1u16 << basis)) != 0 {
                out[basis] += dt * dot(&part, tag);
            }
        }
    }
}

struct SymBand {
    basis: usize,
    src: (usize, usize),
    dst: usize,
    weights: [(usize, E); 2],
}

#[derive(Default)]
struct SymPlane {
    rank: Vec<(usize, Vec<E>, Vec<E>)>,
    sparse: Vec<(usize, usize, E)>,
    bands: Vec<SymBand>,
}

/// Symbolic linear trace accumulator over the 11-scalar affine basis.
pub struct SymLinear {
    grids: Vec<SymGrid>,
    pub rotary_tags: Vec<[[E; 4]; 2]>,
    pub rotary_lanes: [Vec<E>; 2],
    pub band_lanes: [Vec<E>; 2],
    pub goal: Sym,
    planes: Vec<SymPlane>,
    profiles: Vec<Vec<E>>,
    pub rotary: [Vec<E>; 2],
}

impl SymLinear {
    pub fn start() -> Self {
        Self {
            goal: Sym::zero(),
            profiles: Vec::new(),
            grids: Vec::new(),
            rotary_tags: Vec::new(),
            rotary_lanes: Default::default(),
            band_lanes: Default::default(),
            rotary: Default::default(),
            planes: (0..2048).map(|_| SymPlane::default()).collect(),
        }
    }

    pub fn rank_basis(&mut self, basis: usize, p: usize, t: Vec<E>, k: Vec<E>) {
        assert_eq!((t.len(), k.len()), (T, K));
        self.planes[p].rank.push((basis, t, k));
    }

    pub fn rank(&mut self, p: usize, t: Vec<E>, k: Vec<E>) {
        self.rank_basis(BASIS_CONST, p, t, k);
    }

    pub fn word_basis(&mut self, basis: usize, basis_sym: &Sym, p: usize, t: Vec<E>, k: Vec<E>) {
        let bias = scale(sum_pub(&t) * sum_pub(&k), BASE / 2);
        self.goal.add_scaled_assign(basis_sym, -bias);
        self.rank_basis(basis, p, t, k);
    }

    pub fn word(&mut self, p: usize, t: Vec<E>, k: Vec<E>) {
        self.goal -= Sym::constant(scale(sum_pub(&t) * sum_pub(&k), BASE / 2));
        self.rank(p, t, k);
    }

    pub fn sparse_basis(&mut self, basis: usize, p: usize, i: usize, x: E) {
        self.planes[p].sparse.push((basis, i, x));
    }

    pub fn grid(&mut self, t: &[E], k: &[E]) -> usize {
        assert_eq!((t.len(), k.len()), (T, K));
        let b = scale(sum_pub(t), BASE / 2);
        let bias = std::array::from_fn(|i| b * sum_pub(&k[i * 128..][..128]));
        self.grids.push(SymGrid {
            time: t.to_vec(),
            lane: k.to_vec(),
            bias,
            terms: Vec::new(),
        });
        self.grids.len() - 1
    }

    pub fn signed_basis(&mut self, basis: usize, g: usize, p: usize, v: [E; 4]) {
        self.grids[g].terms.push((basis, p, v));
    }

    pub fn signed(&mut self, g: usize, p: usize, v: [E; 4]) {
        self.signed_basis(BASIS_CONST, g, p, v);
    }

    pub fn unsigned(&mut self, g: usize, p: usize, v: [E; 4]) {
        self.goal -= Sym::constant(dot(&self.grids[g].bias, &v));
        self.signed(g, p, v);
    }

    pub fn profile(&mut self, time: Vec<E>) -> usize {
        assert_eq!(time.len(), T);
        self.profiles.push(time);
        self.profiles.len() - 1
    }

    pub fn band_basis(
        &mut self,
        basis: usize,
        p: usize,
        dst: usize,
        src: (usize, usize),
        weights: [(usize, E); 2],
    ) {
        self.planes[p].bands.push(SymBand {
            basis,
            dst,
            src,
            weights,
        });
    }

    pub fn band(&mut self, p: usize, dst: usize, src: (usize, usize), weights: [(usize, E); 2]) {
        self.band_basis(BASIS_CONST, p, dst, src, weights);
    }

    /// Evaluate the 11-scalar public weight basis (`weight[b] + grids[b]`), rotary scalar,
    /// and accumulated `goal` at `(col, time, plane)` without running the sumcheck reduction
    /// (used by `full_36l::replay_stream1_36l` so Stream 2 can close `goal` & `total_weight`).
    pub fn evaluate_public_weights(
        self,
        r: &Registration,
        col: &[E],
        time: &[E],
        plane: &[E],
    ) -> ([E; LINEAR_BASIS_LEN], E, Sym) {
        let mut phases = [[E::zero(); 64]; 4];
        for (idx, v) in phases.iter_mut().enumerate() {
            for (j, (&x, &w)) in self.rotary[idx / 2].iter().zip(time).enumerate() {
                let t = x * w;
                for (a, &c) in v.iter_mut().zip(&r.phase[((idx % 2) * T + j) * 64..][..64]) {
                    *a += scale(t, c);
                }
            }
        }
        let shared: Vec<_> = self.profiles.iter().map(|x| dot(x, time)).collect();
        let grids = self
            .grids
            .par_iter()
            .fold(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut acc, g| {
                    g.evaluate(time, col, plane, &mut acc);
                    acc
                },
            )
            .reduce(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let rotary = (0..2 * L)
            .into_par_iter()
            .map(|i| {
                let l = i / 2;
                let mut labels = [[E::zero(); 4]; 2];
                for b in if i % 2 == 0 { 0..8 } else { 8..10 } {
                    let v = plane[Y + 12 * l + b];
                    for (label, tag) in labels.iter_mut().zip(self.rotary_tags[10 * l + b]) {
                        for (a, z) in label.iter_mut().zip(tag) {
                            *a += z * v;
                        }
                    }
                }
                let head = &r.head[128 * i..];
                let mut acc = E::zero();
                for (k, &v) in col.iter().enumerate() {
                    let j = k % 64;
                    let mut x = E::zero();
                    for (a, label) in labels.iter().enumerate() {
                        let lane = &self.rotary_lanes[a];
                        let h = lane[k ^ 64] * phases[2 * a + 1][j];
                        x += label[k / 128]
                            * (lane[k] * phases[2 * a][j] + if k & 64 == 0 { h } else { -h });
                    }
                    acc += scale(v * x, head[k % 128]);
                }
                acc
            })
            .reduce(E::zero, |x, y| x + y);

        let bands: [[[E; 4]; 4]; 2] = std::array::from_fn(|b| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| {
                    dot(
                        &self.band_lanes[b][128 * j..][..128],
                        &col[128 * k..][..128],
                    )
                })
            })
        });
        let weight = self
            .planes
            .into_par_iter()
            .zip(plane.par_iter().copied())
            .fold(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut acc, (u, tag)| {
                    for (basis, t, k) in u.rank {
                        acc[basis] += tag * dot(&t, time) * dot(&k, col);
                    }
                    for (basis, i, v) in u.sparse {
                        acc[basis] += tag * time[i / K] * col[i % K] * v;
                    }
                    for band in u.bands {
                        let [(i, x), (j, y)] = band.weights;
                        acc[band.basis] += tag
                            * (x * shared[i] + y * shared[j])
                            * bands[band.src.0][band.src.1][band.dst];
                    }
                    acc
                },
            )
            .reduce(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let mut combined = [E::zero(); LINEAR_BASIS_LEN];
        for b in 0..LINEAR_BASIS_LEN {
            combined[b] = weight[b] + grids[b];
        }
        (combined, rotary, self.goal)
    }

    /// Close the 30-var linear trace sumcheck against the 11-scalar `basis_syms` and
    /// an optional masked correction `weight_corr` (covering private sparse jumps/banks/screens).
    pub fn finish<Io: ZkMaskedIo>(
        self,
        io: &mut Io,
        checks: &mut AppCheckCollector,
        r: &Registration,
        basis_syms: &[Sym; LINEAR_BASIS_LEN],
        weight_corr: Option<&Sym>,
    ) -> Result<(Vec<E>, Sym), ZkError> {
        let (point, target) = sym_reduce(io, self.goal, 30, 2)?;
        let value = io.next_masked()?;
        let col = eq(&point[..9]);
        let time = eq(&point[9..19]);
        let plane = eq(&point[19..]);

        let mut phases = [[E::zero(); 64]; 4];
        for (idx, v) in phases.iter_mut().enumerate() {
            for (j, (&x, &w)) in self.rotary[idx / 2].iter().zip(&time).enumerate() {
                let t = x * w;
                for (a, &c) in v.iter_mut().zip(&r.phase[((idx % 2) * T + j) * 64..][..64]) {
                    *a += scale(t, c);
                }
            }
        }
        let shared: Vec<_> = self.profiles.iter().map(|x| dot(x, &time)).collect();
        let grids = self
            .grids
            .par_iter()
            .fold(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut acc, g| {
                    g.evaluate(&time, &col, &plane, &mut acc);
                    acc
                },
            )
            .reduce(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let rotary = (0..2 * L)
            .into_par_iter()
            .map(|i| {
                let l = i / 2;
                let mut labels = [[E::zero(); 4]; 2];
                for b in if i % 2 == 0 { 0..8 } else { 8..10 } {
                    let v = plane[Y + 12 * l + b];
                    for (label, tag) in labels.iter_mut().zip(self.rotary_tags[10 * l + b]) {
                        for (a, z) in label.iter_mut().zip(tag) {
                            *a += z * v;
                        }
                    }
                }
                let head = &r.head[128 * i..];
                let mut acc = E::zero();
                for (k, &v) in col.iter().enumerate() {
                    let j = k % 64;
                    let mut x = E::zero();
                    for (a, label) in labels.iter().enumerate() {
                        let lane = &self.rotary_lanes[a];
                        let h = lane[k ^ 64] * phases[2 * a + 1][j];
                        x += label[k / 128]
                            * (lane[k] * phases[2 * a][j] + if k & 64 == 0 { h } else { -h });
                    }
                    acc += scale(v * x, head[k % 128]);
                }
                acc
            })
            .reduce(E::zero, |x, y| x + y);

        let bands: [[[E; 4]; 4]; 2] = std::array::from_fn(|b| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| {
                    dot(
                        &self.band_lanes[b][128 * j..][..128],
                        &col[128 * k..][..128],
                    )
                })
            })
        });
        let weight = self
            .planes
            .into_par_iter()
            .zip(plane)
            .fold(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut acc, (u, tag)| {
                    for (basis, t, k) in u.rank {
                        acc[basis] += tag * dot(&t, &time) * dot(&k, &col);
                    }
                    for (basis, i, v) in u.sparse {
                        acc[basis] += tag * time[i / K] * col[i % K] * v;
                    }
                    for band in u.bands {
                        let [(i, x), (j, y)] = band.weights;
                        acc[band.basis] += tag
                            * (x * shared[i] + y * shared[j])
                            * bands[band.src.0][band.src.1][band.dst];
                    }
                    acc
                },
            )
            .reduce(
                || [E::zero(); LINEAR_BASIS_LEN],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );

        let mut total_weight = Sym::constant(rotary);
        for b in 0..LINEAR_BASIS_LEN {
            total_weight.add_scaled_assign(&basis_syms[b], weight[b] + grids[b]);
        }
        if let Some(corr) = weight_corr {
            total_weight += corr;
        }
        checks.assert_mul(value.clone(), total_weight, target);
        Ok((point, value))
    }
}

// ============================================================================
// 3. Symbolic Transformer Stages (`ranges` .. `rows`)
// ============================================================================

pub struct SymRanges {
    pub plane: Vec<E>,
    pub time: [Vec<E>; 2],
    pub lane: [Vec<E>; 2],
    pub bool_eval: Sym,
}

fn sym_digit_end(f: &mut SymLinear, z: &[E; 2], end: SymEnd, tag: E, width: usize) {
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

/// Symbolic `ranges::Ranges::read` with Leak 1 closed (`eq`-Booleanity replaces `ones[32]`
/// and folds directly into `SymLinear` on `CNT`).
pub fn sym_ranges<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    bool_bits: usize,
) -> Result<SymRanges, ZkError> {
    let z = [io.draw_coin(), io.draw_coin()];
    let (r0, end0) = sym_range_tree(io, checks, z[0], 30)?;
    let (r1, end1) = sym_range_tree(io, checks, z[0], 30)?;
    let prod0 = io.next_masked()?;
    let prod1 = io.next_masked()?;
    let product = io.next_masked()?;
    checks.assert_mul(r0[0].clone(), r0[1].clone(), prod0.clone());
    checks.assert_mul(r1[0].clone(), r1[1].clone(), prod1.clone());
    checks.assert_mul(prod0, prod1, product.clone());

    let (v, c) = sym_count_tree(io, checks, 16)?;
    let (w, d) = sym_count_tree(io, checks, 20)?;
    let comb_v = sym_combine(io, checks, &v[..32])?;
    let comb_w = sym_combine(io, checks, &w[..32])?;
    checks.assert_mul(comb_v, comb_w, product);

    // Leak 1 closed: eq-Booleanity over CNT bit-columns (0 leaked popcounts), bound into Linear!
    let tau_bool: Vec<E> = (0..bool_bits).map(|_| io.draw_coin()).collect();
    let (bool_pt, bool_eval) = replay_eq_booleanity(bool_bits, &tau_bool, io, checks)?;
    let tag_bool = io.draw_coin();
    f.goal.add_scaled_assign(&bool_eval, tag_bool);
    // Fold bool_pt (9 low col bits, remaining time/plane bits) into CNT planes of SymLinear.
    let col_b = eq(&bool_pt[..9.min(bool_bits)]);
    let mut col_pad = vec![E::zero(); K];
    col_pad[..col_b.len()].copy_from_slice(&col_b);
    let mut time_pad = vec![E::zero(); T];
    if bool_bits > 9 {
        let t_bits = (bool_bits - 9).min(10);
        let tb = eq(&bool_pt[9..9 + t_bits]);
        time_pad[..tb.len()].copy_from_slice(&tb);
    } else {
        time_pad[0] = E::one();
    }
    let bool_grid = f.grid(&time_pad, &col_pad);
    if bool_bits > 19 {
        for (j, pl) in eq(&bool_pt[19..]).into_iter().enumerate() {
            if j < 68 {
                f.signed(bool_grid, CNT + j, [tag_bool * pl; 4]);
            }
        }
    } else {
        f.signed(bool_grid, CNT, [tag_bool; 4]);
    }

    let tag = [
        io.draw_coin(),
        io.draw_coin(),
        io.draw_coin(),
        io.draw_coin(),
    ];
    sym_digit_end(f, &z, c, tag[0], 16);
    sym_digit_end(f, &z, d, tag[1], 20);

    let mut r = SymRanges {
        plane: Vec::with_capacity(WORDS),
        time: Default::default(),
        lane: Default::default(),
        bool_eval,
    };
    for (j, end) in [end0, end1].into_iter().enumerate() {
        f.goal.add_scaled_assign(&end.v, tag[2 + j]);
        r.lane[j] = eq(&end.x[..9]);
        r.time[j] = eq(&end.x[9..19]);
        r.plane.extend(scaled_pub(&eq(&end.x[19..]), tag[2 + j]));
    }
    f.goal -= Sym::constant(mark() * sum_pub(&r.plane[WIDE..]));
    let grid = f.grid(&r.time[0], &r.lane[0]);
    for p in (0..AUX).chain(HEAD..CNT).chain(BAND..BAND + STRIPS) {
        f.unsigned(grid, p, [r.plane[p]; 4]);
    }
    let offset = (2 * NEG + 3 * POS) / K;
    let t = &r.time[0];
    let mut a = vec![E::zero(); T];
    for j in offset..offset + POS / K {
        let u = r.plane[EXT] * t[j];
        a[j] -= u;
        a[j - POS / K] -= u;
        f.goal -= Sym::constant(scale(u, 1023));
    }
    f.word(EXT, a, r.lane[0].clone());
    Ok(r)
}

pub struct SymPrefix {
    pub state: Sym,
    pub rho: E,
    pub b: E,
    pub g: E,
    pub axis: Vec<E>,
    pub stage: Vec<E>,
    pub z: E,
    pub time: Vec<E>,
    pub channel: Vec<E>,
    pub level: Vec<E>,
    pub suffix: Vec<E>,
}

/// Symbolic `prefix::Prefix::read`.
pub fn sym_prefix<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
) -> Result<SymPrefix, ZkError> {
    let seed: Vec<E> = (0..20).map(|_| io.draw_coin()).collect();
    let (z, b, g) = (seed[0], seed[1], seed[2]);
    let axis = eq(&seed[3..13]);
    let stage = eq(&seed[13..]);
    let total = io.next_masked()?;
    let (point, v) = sym_reduce(io, total.clone(), 29, 2)?;
    let state = io.next_masked()?;
    let y = io.next_masked()?;
    checks.assert_mul(state.clone(), y.clone(), v);
    let rho = io.draw_coin();
    let time = eq(&point[9..19]);
    let level = eq(&point[22..]);
    let mut q = point[..9].to_vec();
    q.extend_from_slice(&point[19..22]);
    let mut channel = eq(&q);
    channel.truncate(H);
    let mut suffix = level[..ST].to_vec();
    for i in (0..ST - 1).rev() {
        suffix[i] = suffix[i] + suffix[i + 1];
    }
    f.goal.add_scaled_assign(&y, rho);
    f.goal -= &total;
    Ok(SymPrefix {
        rho,
        b,
        g,
        axis,
        stage,
        state,
        z,
        time,
        channel,
        level,
        suffix,
    })
}

pub struct SymExact {
    pub col: Vec<E>,
    pub time: Vec<E>,
    pub screen_beta_sum: Sym,
    pub screen_win_id: Sym,
    pub screen_gap: Sym,
    pub tf_tok_in_shifted: Sym,
    pub tf_tok_out: Sym,
}

/// Symbolic `screen::Exact::read` with Leak 4 closed (fixed-capacity private greedy shortlist
/// + 40-bit non-negative gap Booleanity + teacher-forcing continuity replacing clear `a.screens`).
pub fn sym_screen<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    r: &Registration,
    w: &SymRanges,
    shortlist_bits: usize,
) -> Result<SymExact, ZkError> {
    let _v: Vec<E> = (0..512 + T).map(|_| io.draw_coin()).collect();
    let _row: Vec<E> = (0..T).map(|_| io.draw_coin()).collect();
    let _u = io.draw_coin();
    let cross = io.next_masked()?;
    let z = io.draw_coin();
    // Private shortlist gate contribution (sum of masked shortlist scores & screen errors).
    let private_gate_term = io.next_masked()?;
    let mut gate = cross.mul_pub(z);
    gate += &private_gate_term;

    let (point, v) = sym_reduce(io, gate, 22, 2)?;
    let x = io.next_masked()?;
    let y = io.next_masked()?;
    checks.assert_mul(x.clone(), y.clone(), v);
    let rho = [io.draw_coin(), io.draw_coin()];
    let mut col = eq(&point[..12]);
    col.truncate(H);
    let weights = eq(&point[12..]);

    f.goal.add_scaled_assign(&x, rho[0]);
    f.goal.add_scaled_assign(&y, rho[1]);
    // Private screen cut/error/listed contribution to f.goal and coarse projection.
    let screen_goal_corr = io.next_masked()?;
    let screen_beta_sum = io.next_masked()?;
    f.goal += &screen_goal_corr;

    // Public active-domain upper bound over all T positions (masked by active indicator in private_corr).
    let gain: Vec<E> = weights.iter().map(|&wt| wt * rho[0]).collect();
    let query: Vec<E> = weights.iter().map(|&wt| wt * rho[0] * z).collect();
    let time: Vec<E> = w.time[1].iter().map(|&t| -t).collect();
    let gained: Vec<E> = col
        .iter()
        .zip(&r.gain)
        .map(|(&c, &g)| scale(c, g))
        .collect();
    for (i, k) in gained.as_chunks::<K>().0.iter().enumerate() {
        f.rank(5 * (ST - 1) + i, gain.clone(), k.to_vec());
    }
    for (j, k) in col.as_chunks::<K>().0.iter().enumerate() {
        f.rank(COARSE + j, query.clone(), k.to_vec());
    }

    // Leak 4a: fixed-capacity padded private greedy shortlist + 40-bit non-negative gap Booleanity.
    let shortlist = replay_private_greedy_shortlist(shortlist_bits, io, checks)?;
    // Leak 4b: teacher-forcing continuity over 10-var hidden token streams bound to C_in/C_out.
    let tau_tf: Vec<E> = (0..10).map(|_| io.draw_coin()).collect();
    let cont = replay_teacher_forcing_continuity(&tau_tf, io, checks)?;

    Ok(SymExact {
        col,
        time,
        screen_beta_sum,
        screen_win_id: shortlist.win_id_eval,
        screen_gap: shortlist.gap_eval,
        tf_tok_in_shifted: cont.tok_in_shifted_eval,
        tf_tok_out: cont.tok_out_eval,
    })
}

// ============================================================================
// 4. Symbolic `Column` & `Lookup` (`column.rs` + `lookup.rs` + Leak 3 `emb_logup`)
// ============================================================================

fn corner(x: &[E]) -> E {
    x.iter().copied().fold(E::one(), |a, b| a * b)
}

fn bit_index(x: &[E]) -> E {
    x.iter().rev().fold(E::zero(), |v, &b| v + v + b)
}

fn column_labels(r: &Registration, z: E, x: &[E]) -> [E; DB] {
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

fn sym_slices_const(f: &mut SymLinear, x: &[E], coeff: &[E; 30]) {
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

fn sym_slices_alpha31(f: &mut SymLinear, alpha31: &Sym, x: &[E], coeff: &[E; 30]) {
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

pub struct SymColumn {
    pub point: Vec<E>,
    pub values: Vec<Sym>,
    pub alpha: Vec<Sym>,
    pub active: bool,
    pub unit: E,
    pub factor: E,
    pub claim: Sym,
}

impl SymColumn {
    pub fn begin<Io: ZkMaskedIo>(
        io: &mut Io,
        r: &Registration,
        z: E,
        total: Sym,
    ) -> Result<Self, ZkError> {
        let eta = io.draw_coin();
        let (point, goal) = sym_reduce(io, total, 18, 2)?;
        let mut values = Vec::with_capacity(8 * DB);
        for _ in 0..(8 * DB) {
            values.push(io.next_masked()?);
        }
        let mut alpha = Vec::with_capacity(DB);
        for chunk in values.as_chunks::<8>().0 {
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
            alpha.push(a);
        }
        let lbl = column_labels(r, z, &point);
        let mut claim = -goal;
        claim -= &sym_dot(&lbl, &alpha);
        let theta = corner(&point);
        let active = !theta.is_zero();
        let unit = if active { theta } else { E::one() };
        Ok(Self {
            point,
            values,
            alpha,
            active,
            unit,
            factor: eta * unit,
            claim,
        })
    }

    pub fn sites(&self, f: &mut SymLinear, x: &[E], g: E, w: E) -> Result<(), ZkError> {
        let (q, h) = x.split_at(18);
        let mask = eq(h);
        let tags = &mask[91..91 + DB];
        let center = (GAP + BELOW) as i64;
        let mut key = tags[0] * (E::one() - q[17]) * (mark() + num(center));
        let index18 = bit_index(q);
        for (i, &v) in tags[..31].iter().enumerate() {
            key += v * (index18 + num((i * DICT) as i64 - center));
        }
        let last = tags[31];
        let fixed = q[15..].iter().fold(last, |acc, &d| acc * (E::one() - d));
        key += fixed * (bit_index(&q[..15]) + num((31 * DICT) as i64 - center));
        let unit_inv = self.unit.inverse().ok_or(ZkError::InvalidRelation {
            reason: "column unit inverse",
        })?;
        let eq_q = eq_at(q, &self.point);
        let weight = sym_dot(tags, &self.alpha);
        f.goal -= Sym::constant(g * key);
        f.goal.add_scaled_assign(&weight, -(w * eq_q * unit_inv));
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
        sym_slices_const(f, q, &co);
        Ok(())
    }

    pub fn finish(&self, f: &mut SymLinear, z: E, kernel: &Sym, rho: E) {
        f.goal.add_scaled_assign(&self.claim, rho);
        f.goal.add_scaled_assign(kernel, -(rho * self.factor));
        let x = &self.point;
        let v_pub = rho * corner(&x[14..]) * z;
        f.goal
            .add_scaled_assign(&self.alpha[31], -scale(v_pub, 4100));
        let mut co = [E::zero(); 30];
        co[26] = v_pub;
        co[27] = scale(v_pub, BASE);
        sym_slices_alpha31(f, &self.alpha[31], x, &co);
    }
}

pub struct SymLookup {
    pub point: Vec<E>,
    pub values: Vec<Sym>,
    pub alpha31: Sym,
    pub gates: Vec<crate::lookup::Gate>,
    pub triangle: Vec<crate::lookup::Causal>,
    pub diag: Vec<E>,
    pub heads: Vec<crate::lookup::ReadHead>,
    pub weighted_emb_sum: Sym,
    pub eta: E,
}

fn sym_shift(f: &mut SymLinear, g: E, first: usize, labels: &[E], t: Vec<E>) {
    let mut col = vec![E::zero(); 3 * K];
    for (j, &v) in labels.iter().enumerate() {
        col[first + j] = g * v;
    }
    f.goal -= Sym::constant(sum_pub(&t) * sum_pub(&col) * (mark() - num(1 << 31)));
    for (b, w) in col.as_chunks::<K>().0.iter().enumerate() {
        f.word(ATT + b, t.clone(), w.to_vec());
        f.word(ATT + 3 + b, t.clone(), scaled_pub(w, num(BASE)));
    }
}

fn sym_masses(f: &mut SymLinear, q: &[E], eta: E) {
    let mut current = vec![E::zero(); 3 * K];
    let mut prev = current.clone();
    for j in 0..A {
        current[j] = -eta * q[T + 2 * j];
        prev[j] = eta * q[T + 2 * j + 1];
    }
    let t = &q[..T];
    f.goal += Sym::constant(
        sum_pub(t) * (scale(sum_pub(&current), MASS) - scale(sum_pub(&prev), MASS + 1)),
    );
    for b in 0..3 {
        f.word(ATT + 6 + b, t.to_vec(), current[b * K..][..K].to_vec());
        f.word(ATT + 9 + b, t.to_vec(), prev[b * K..][..K].to_vec());
    }
}

/// Symbolic `lookup::Lookup::read` with Leak 3 closed (`replay_emb_logup` replaces clear `a.ids`).
pub fn sym_lookup<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    r: &Registration,
    p: &SymPrefix,
) -> Result<SymLookup, ZkError> {
    let q: Vec<E> = (0..T + 2 * A).map(|_| io.draw_coin()).collect();
    let other = [io.next_masked()?, io.next_masked()?, io.next_masked()?];
    let z = io.draw_coin();
    let total = io.next_masked()?;
    let poles = io.draw_coin();
    let column = SymColumn::begin(io, r, z, total.clone())?;
    let mut kernel = Sym::zero();
    let mut ends = Vec::with_capacity(5);
    for k in [28, 28, 28, 27, 25] {
        let (part, end) = sym_fraction_tree(io, checks, poles, k)?;
        kernel += &part;
        ends.push(end);
    }

    let mut gates = Vec::with_capacity(2);
    let mut triangle = Vec::with_capacity(4);
    let mut heads = Vec::with_capacity(A);
    let mut diag = Vec::new();
    let mut diag_entries = Vec::new();
    for (i, end) in ends.into_iter().enumerate() {
        let g = io.draw_coin();
        let w = -(g * end.t);
        f.goal.add_scaled_assign(&end.difference, g);
        let x = &end.x;
        if i == 4 {
            column.sites(f, x, g, w)?;
        }
        let w = if column.active { w } else { E::zero() };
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
            gates.push(crate::lookup::Gate {
                time,
                col,
                beta: [g, w * z],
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
            sym_shift(f, g, first, labels, time);
            let slab = triangle.len();
            triangle.push(crate::lookup::Causal {
                key: k,
                query: (0..T)
                    .map(|t| u[if t < T / 2 { T / 2 - 1 - t } else { t - T / 2 }])
                    .collect(),
                diagonal: vec![E::zero(); T],
            });
            for &s in labels {
                heads.push((slab, -g * s, w * s));
            }
        }
        if i == 4 {
            let mut t = eq(&x[..9]);
            t.resize(T, E::zero());
            let row = eq(&x[9..19]);
            let labels: Vec<_> = (0..A).map(|k| row[k % T] * h[44 + k / T]).collect();
            diag_entries = labels.iter().map(|&v| (-g * v, w * v)).collect();
            sym_shift(f, g, 0, &labels, t.clone());
            diag = t;
        }
    }
    let finish_rho = io.draw_coin();
    column.finish(f, z, &kernel, finish_rho);
    let coeff = io.draw_coin();
    let eta = coeff * z * z;
    f.goal.add_scaled_assign(&total, coeff);
    f.goal.add_scaled_assign(&other[0], -coeff);
    f.goal.add_scaled_assign(&other[1], -(coeff * z));
    f.goal.add_scaled_assign(&other[2], -(coeff * z * z * z));
    f.goal.add_scaled_assign(&p.state, -eta);
    sym_masses(f, &q, eta);

    // Leak 3 closed: 1,024-read LogUp embedding lookup replacing clear `a.ids`.
    let alpha_emb = io.draw_coin();
    let beta_emb = io.draw_coin();
    let tau_in: Vec<E> = (0..10).map(|_| io.draw_coin()).collect();
    let tau_tab: Vec<E> = (0..18).map(|_| io.draw_coin()).collect();
    let emb = replay_emb_logup(alpha_emb, beta_emb, &tau_in, &tau_tab, io, checks)?;

    let projections = |v: &[E]| (sum_pub(v), z * dot(v, &q[..T]));
    let (ds, dt) = projections(&diag);
    let mut paths = Vec::with_capacity(triangle.len());
    for tri in &triangle {
        let rows = tri.row_sums();
        let (s, t) = projections(&rows);
        let mut col = tri.suffix(&p.time);
        for j in 0..T {
            col[j] -= p.time[j] * rows[j];
        }
        paths.push((s, t, f.profile(col)));
    }
    let baseline = f.profile(p.time.clone());
    let heads = heads
        .into_iter()
        .zip(diag_entries)
        .enumerate()
        .map(|(h, ((slab, key, a), (diag_w, b)))| {
            let v = q[T + 2 * h] + z * q[T + 2 * h + 1];
            let (s, t, path) = paths[slab];
            f.goal -= Sym::constant(a * (s + v * t) + b * (ds + v * dt));
            let u = scale(p.suffix[2 * (h / 32) + 1], 64);
            crate::lookup::ReadHead {
                slab,
                key,
                diag: diag_w,
                value: [(path, z * a * u), (baseline, scale(-eta * u, MASS))],
            }
        })
        .collect();
    let alpha31 = column.alpha[31].clone();
    Ok(SymLookup {
        point: column.point,
        values: column.values,
        alpha31,
        gates,
        triangle,
        diag,
        heads,
        weighted_emb_sum: emb.weighted_emb_sum,
        eta,
    })
}

// ============================================================================
// 5. Symbolic `moments::read`
// ============================================================================

struct SymMoments {
    tag: Vec<E>,
    clock: Vec<E>,
    z: E,
    mix: [E; 2],
    lane: Vec<E>,
    time: Vec<E>,
    plane: Vec<E>,
}

impl SymMoments {
    fn weight(&self, j: usize, k: usize) -> E {
        self.plane[NQ + 3 * k + j / K] * self.lane[j % K]
    }
    fn right(&self, j: usize, k: usize) -> E {
        self.mix[1] * self.weight(j, k)
    }
    fn rows(&self, f: &mut SymLinear, r: &SymRanges) {
        let clock = times_pub(&self.time, &self.clock);
        let cs = sum_pub(&self.clock);
        let ct = sum_pub(&clock);
        for p in 0..3 {
            let a = &r.plane[RHEAD + p..];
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
                *v = r.lane[1][idx];
                let t = &self.tag[7 * b..];
                let x: [E; 7] = std::array::from_fn(|l| self.mix[0] * self.z * self.weight(b, l));
                let y: [E; 7] = std::array::from_fn(|l| self.right(b, l));
                f.goal += Sym::constant(cs * (scale(t[1], 32768) + scale(t[6], BASE)));
                let m = -y[1] * t[6];
                let h = x[0] + scale(x[3], 64);
                let a = h + x[6];
                let g = y[0] * t[0] - scale(y[2] * t[5], 64);
                let zero = E::zero();
                let u = [
                    a,
                    scale(a, BASE),
                    h,
                    scale(h, BASE),
                    zero,
                    zero,
                    x[4] + x[4],
                    x[3],
                    x[1],
                    zero,
                    x[2] - x[4],
                    x[5],
                ];
                let w = [
                    g,
                    scale(g, BASE),
                    g,
                    scale(g, BASE),
                    zero,
                    zero,
                    m + m + y[2] * t[4],
                    zero,
                    zero,
                    y[1] * t[1],
                    y[1] * t[3] + y[2] * t[2] - m,
                    zero,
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
                f.word(dst, r.time[1].clone(), scaled_pub(&mask, limb[ii]));
                f.word(dst, self.time.clone(), x);
                f.word(dst, clock.clone(), y);
            }
        }
    }
    fn lanes(&self, f: &mut SymLinear, r: &SymRanges, c: &Registration) {
        let half = num(HALF);
        let inv = num(BASE).inverse().unwrap();
        let tu = times_pub(&self.time, &r.time[1]);
        let tv = times_pub(&self.time, &r.time[0]);
        f.rotary = [r.time[1].clone(), tv.clone()];
        let su = sum_pub(&tu);
        let sv = sum_pub(&tv);
        let u0 = f.grid(&r.time[1], &r.lane[1]);
        let v0 = f.grid(&r.time[0], &r.lane[0]);
        let u1 = f.grid(&tu, &r.lane[1]);
        let v1 = f.grid(&tv, &r.lane[0]);
        f.rotary_lanes = [r.lane[1].clone(), r.lane[0].clone()];
        let sums =
            |i: usize| std::array::from_fn::<_, 4, _>(|b| sum_pub(&r.lane[i][b * 128..][..128]));
        let (cu, cv) = (sums(1), sums(0));
        for p in 0..L * 10 {
            let layer = p / 10;
            let mut g = [E::zero(); 4];
            let (mut h, mut low, mut high) = (g, g, g);
            let mut labels = [g; 2];
            let u = r.plane[LOW + p];
            let v = r.plane[AUX + p];
            f.goal += Sym::constant(half * u);
            for a in 0..4 {
                let j = 4 * p + a;
                let s = self.right(j, 2);
                let d = self.right(j, 3);
                let step = self.right(j, 4);
                let z = self.right(j, 5);
                f.goal -= Sym::constant(
                    su * u * cu[a] * (s * (half + num(BASE)) + d * half - z)
                        + sv * v * cv[a] * z * half,
                );
                g[a] = -s * v;
                h[a] = (-s + inv * (z - d - step)) * u;
                low[a] = -d * u;
                high[a] = -z * v;
                let gain = 1 << c.exp[48 * layer + 4 * (p % 10) + a];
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
    }
    fn energy(&self, f: &mut SymLinear, o: &SymLookup, c: &Registration) {
        let clock = times_pub(&self.time, &self.clock);
        let suffix: Vec<_> = o
            .triangle
            .iter()
            .map(|x| f.profile(x.suffix(&self.time)))
            .collect();
        let diagonal = f.profile(times_pub(&self.time, &o.diag));
        f.band_lanes[0] = self.lane.clone();
        let grid = f.grid(&self.time, &self.lane);
        let timed = f.grid(&clock, &self.lane);
        for b in 0..10 * L {
            let (l, j) = if b < NQ {
                (b / 8, b % 8)
            } else {
                ((b - NQ) / 2, 8 + b % 2)
            };
            let plane = 10 * l + j;
            let k = self.plane[b];
            let y = Y + 12 * l + j;
            f.signed(grid, y, [self.mix[0] * k; 4]);
            let coef = self.mix[1] * self.z * k;
            let channels = std::array::from_fn(|i| {
                let h = 4 * j + i;
                scale(
                    coef * self.tag[7 * (40 * l + h)],
                    -(128i64 << (2 * c.exp[l * 48 + h])),
                )
            });
            f.signed(timed, y, channels);
            if b < NQ {
                f.signed(grid, ROT + plane, [self.mix[0] * self.z * k; 4]);
                for head in 0..4 {
                    let h = &o.heads[4 * b + head];
                    let w = self.mix[1] * k;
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
}

/// Symbolic `moments::read`.
pub fn sym_moments<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    w: &SymRanges,
    o: &SymLookup,
    c: &Registration,
) -> Result<(), ZkError> {
    let grid = f.grid(&w.time[1], &w.lane[1]);
    for j in 0..12 * L {
        f.goal -= Sym::constant(scale(w.plane[REM + j], 32768));
        f.signed(grid, Y + j, [scale(w.plane[REM + j], -BASE); 4]);
    }
    let tag: Vec<E> = (0..7 * NY).map(|_| io.draw_coin()).collect();
    let clock: Vec<E> = (0..T).map(|_| io.draw_coin()).collect();
    let v = [io.next_masked()?, io.next_masked()?, io.next_masked()?];
    f.goal -= &v[1];
    let z = io.draw_coin();
    let mut init_goal = v[0].clone();
    init_goal.add_scaled_assign(&v[1], z);
    init_goal.add_scaled_assign(&v[2], z * z);
    let (p, k) = sym_reduce(io, init_goal, 28, 2)?;
    let x = [io.next_masked()?, io.next_masked()?];
    checks.assert_mul(x[0].clone(), x[1].clone(), k);
    let mix = [io.draw_coin(), io.draw_coin()];
    f.goal.add_scaled_assign(&x[0], mix[0]);
    f.goal.add_scaled_assign(&x[1], mix[1]);
    let m = SymMoments {
        tag,
        clock,
        z,
        mix,
        lane: eq(&p[..9]),
        time: eq(&p[9..19]),
        plane: eq(&p[19..]),
    };
    m.rows(f, w);
    m.lanes(f, w, c);
    m.energy(f, o, c);
    Ok(())
}

// ============================================================================
// 6. Symbolic `matrix::Reads::check` (11-scalar basis + Leak 3 `emb_logup`)
// ============================================================================

pub struct SymMatrixOut {
    pub point: Vec<E>,
    pub weights: [Sym; 4],
    pub d: Sym,
    pub logical: [Sym; 4],
    pub d_log: [Sym; 4],
}

/// Symbolic `matrix::Reads::check`.
/// Binds Leak 3 (`o.weighted_emb_sum`) and Leak 4 (`e.screen_beta_sum`) into `f.goal` via
/// `logical[0]` (`ProductRow`s with `logical[0]`) and tags all trace-weight reads with
/// `BASIS_MAT_LOG0 + seg`, `BASIS_MAT_DLOG0 + seg`, and `BASIS_MAT_D`.
#[allow(clippy::too_many_arguments)]
pub fn sym_matrix<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    r: &Registration,
    w: &SymRanges,
    p: &SymPrefix,
    e: &SymExact,
    o: &SymLookup,
) -> Result<SymMatrixOut, ZkError> {
    let total = io.next_masked()?;
    f.goal -= &total;
    let (row, t) = sym_reduce(io, total, 9, 3)?;
    let (active, c) = sym_reduce(io, t, 10, 2)?;
    let d = io.next_masked()?;
    let lambda = io.draw_coin();
    let mut col_init = c;
    col_init.add_scaled_assign(&d, lambda);
    let (col, goal) = sym_reduce(io, col_init, 21, 2)?;
    let weights: [Sym; 4] = [
        io.next_masked()?,
        io.next_masked()?,
        io.next_masked()?,
        io.next_masked()?,
    ];
    let gamma = io.draw_coin();
    f.goal.add_scaled_assign(&goal, gamma);

    let lane = eq(&col[..9]);
    let high = eq(&col[9..]);
    let ar = eq(&row);
    let mask = eq(&active);

    let mut logical = weights.clone();
    for &(k, delta) in &r.edits {
        let tile = k / TILE;
        logical[tile / SEG] +=
            Sym::constant(scale(ar[k / K % K] * lane[k % K] * high[tile % SEG], delta));
    }

    // Define the 4 bilinear product scalars `d_log[seg] = d * logical[seg]` (`d` is MaskedOperand -> 0 aux slots).
    let d_log: [Sym; 4] = [
        io.next_masked()?,
        io.next_masked()?,
        io.next_masked()?,
        io.next_masked()?,
    ];
    for seg in 0..4 {
        checks.assert_mul(d.clone(), logical[seg].clone(), d_log[seg].clone());
    }

    let known = |src: &[E]| {
        src.as_chunks::<K>()
            .0
            .iter()
            .map(|v| dot(v, &lane))
            .collect::<Vec<_>>()
    };
    let last = mask[1023];
    let prefix = known(&p.channel);

    // Coarse embedding reads (all 5*EMB = 1,485 tiles lie in segment 0 -> BASIS_MAT_LOG0 + 0).
    let mut coarse = [E::zero(); 5];
    let q = dot(&ar, &w.lane[1]) * last;
    for b in 0..EMB {
        let n = K.min(V - b * K);
        let mass = if n == K {
            q
        } else {
            last * dot(&ar[..n], &w.lane[1][..n])
        };
        let tag = mass * w.plane[OUT + b];
        for (k, slot) in coarse.iter_mut().enumerate() {
            *slot += tag * gamma * high[(5 * b + k) % SEG];
        }
    }
    // Leak 3 & Leak 4 bound directly via `logical[0]` (`emb_in_prod = logical[0] * (emb + screen)`).
    let emb_and_screen_prod = io.next_masked()?;
    let mut emb_plus_screen = o.weighted_emb_sum.clone();
    emb_plus_screen += &e.screen_beta_sum;
    checks.assert_mul(
        weights[0].clone(),
        emb_plus_screen.mul_pub(last * gamma),
        emb_and_screen_prod.clone(),
    );
    // Account for the public `r.edits` offset on segment 0 (note all 54 edits are in layers 34-35, segment >= 3,
    // so `logical[0] == weights[0]` identically; assert that invariant directly!).
    debug_assert!(r.edits.iter().all(|&(k, _)| (k / TILE) / SEG != 0));
    f.goal -= &emb_and_screen_prod;

    let grid = f.grid(&e.time, &lane);
    for (i, v) in coarse.into_iter().enumerate() {
        f.signed_basis(BASIS_MAT_LOG0, grid, COARSE + i, [v; 4]);
    }

    let rem = f.grid(&w.time[1], &lane);
    let slabs: Vec<_> = o
        .gates
        .iter()
        .map(|g| {
            let scaled: Vec<_> = g.time.iter().zip(&p.time).map(|(&a, &b)| a * b).collect();
            let x = dot(&ar, &g.col);
            (
                f.grid(&g.time, &lane),
                f.grid(&scaled, &lane),
                last * x * g.beta[0],
                x * g.beta[1], // multiplied by `d` via BASIS_MAT_DLOG0 + seg
            )
        })
        .collect();
    f.band_lanes[1] = ar.clone();

    let fixed_sym = |data: &[E], left: usize, tag: E| -> Sym {
        let mut out = Sym::zero();
        for (k, &v) in data.iter().enumerate() {
            let tile = left + k;
            out.add_scaled_assign(&logical[tile / SEG], gamma * high[tile % SEG] * v * tag);
        }
        out
    };

    for l in 0..L {
        let base = MD + l * STRIP;
        let mut inputs = [[E::zero(); 5]; 4];
        for k in 0..12 {
            let tag = w.plane[REM + 12 * l + k] * q;
            #[allow(clippy::needless_range_loop)]
            for ch in 0..5 {
                let tile = base + 5 * k + ch;
                let seg = tile / SEG;
                inputs[seg][ch] += tag * gamma * high[tile % SEG];
            }
        }
        for (seg, w5) in inputs.iter().enumerate() {
            if w5.iter().any(|x| !x.is_zero()) {
                for (i, &v) in w5.iter().enumerate() {
                    f.signed_basis(BASIS_MAT_LOG0 + seg, rem, 5 * (2 * l) + i, [v; 4]);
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
            let mut gate = [[E::zero(); 5]; 4];
            let mut up = [[E::zero(); 5]; 4];
            let (first, second, g_coeff, u_coeff) = slabs[b / 512];
            for (j, &z) in mask.iter().enumerate().take(end).skip(b) {
                let v = o.gates[j / 512].tiles[j % 512];
                let i = base + 5 * (j % 19);
                for ch in 0..5 {
                    let tg = i + GM + ch;
                    gate[tg / SEG][ch] += v * g_coeff * gamma * high[tg % SEG];
                    let tu = i + UM + ch;
                    up[tu / SEG][ch] +=
                        z * v * u_coeff * p.suffix[2 * l + 2] * gamma * high[tu % SEG];
                }
                f.goal -= &fixed_sym(&prefix, i + DM, z * lambda);
            }
            for seg in 0..4 {
                if gate[seg].iter().any(|x| !x.is_zero()) {
                    for (i, &v) in gate[seg].iter().enumerate() {
                        f.signed_basis(BASIS_MAT_LOG0 + seg, first, 5 * (2 * l + 1) + i, [v; 4]);
                    }
                }
                if up[seg].iter().any(|x| !x.is_zero()) {
                    for (i, &v) in up[seg].iter().enumerate() {
                        f.signed_basis(BASIS_MAT_DLOG0 + seg, second, 5 * (2 * l + 1) + i, [v; 4]);
                    }
                }
            }
            b = end;
        }
        for j in 0..8 {
            let h = l * 8 + j;
            let z = mask[NF + h];
            f.goal -= &fixed_sym(&prefix, base + OM + 5 * j, z * lambda);
            let v_pub = scale(
                gamma * high[SEG - 1] * lane[K - 1] * z,
                1 << r.exp[l * 48 + 40 + j],
            );
            for k in 0..4 {
                let w_band = o.heads[4 * h + k].value.map(|(i, wt)| (i, wt * v_pub));
                f.band_basis(BASIS_MAT_D, Y + 12 * l + 10 + j / 4, j % 4, (1, k), w_band);
            }
        }
    }

    let mut point = col[..9].to_vec();
    point.extend(row);
    point.extend_from_slice(&col[9..]);
    Ok(SymMatrixOut {
        point,
        weights,
        d,
        logical,
        d_log,
    })
}

// ============================================================================
// 7. Symbolic `rows::read` (full degree-3 `polynomial` + Leak 2 private edits/jumps)
// ============================================================================

fn transpose_tags(tags: &[E]) -> [E; 56] {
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

/// Lower the exact degree-3 `rows::polynomial` over 32 masked `Sym` evaluations `x[0..32]`
/// and 15 public/masked context entries `ctx[0..15]` (`x[32..47]`) into ONE bilinear
/// `ProductRow` (merging shared `MaskedOperand`s `d` and `inv` -> only 1 aux slot total!).
#[allow(clippy::too_many_arguments)]
pub fn assert_sym_row_polynomial(
    checks: &mut AppCheckCollector,
    x: &[Sym; ROWS_TERMS],
    ctx_pub: &[E; 15],
    z: E,
    rho: E,
    eta: E,
    k: &[E],
    final_claim: Sym,
) {
    let regular = ctx_pub[0];
    let beta = ctx_pub[1];
    let out = ctx_pub[2];
    let half = ctx_pub[3];
    let tr_alpha = ctx_pub[4];
    let tr = ctx_pub[5];
    let tr_sc = ctx_pub[6];
    let tr_dc = ctx_pub[7];
    let add = ctx_pub[8];
    let b = ctx_pub[9];
    let axis = ctx_pub[10];
    let probe = ctx_pub[11];
    let target = ctx_pub[12];
    let cap = ctx_pub[13];
    let live = ctx_pub[14];

    let mut select = Sym::zero();
    let mut m = Sym::zero();
    let mut first = Sym::zero();
    let mut pairs: Vec<(Sym, Sym)> = Vec::with_capacity(21);
    let mut linear_lhs = Sym::zero();

    for (i, v) in x[..13].iter().enumerate() {
        let w = 1i64 << (8 + i);
        select += v;
        m.add_scaled_assign(v, num(w));
        first.add_scaled_assign(v, num(1 + (w * BASE / 2 - BASE + w - 2) / (w - 1)));
        // probe * k[i] * v * (v - 1)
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

    let step = &m - &Sym::constant(regular);
    let c = j + &Sym::constant(regular);
    let bit = &c - &q.scale_i64(2);
    let a = d - &step;
    let n = &Sym::constant(cap) - slack;
    let upper = h.scale_i64(M24) + l;
    let lower = h1.scale_i64(M24) + l1;
    let mut zero_expr = j.clone();
    for s in [q, slack, v_sym, w_sym, h, l, h1, l1] {
        zero_expr += s;
    }

    // k[13]: select - regular (affine)
    linear_lhs.add_scaled_assign(&(&select - &Sym::constant(regular)), probe * k[13]);
    // k[14]: j - first - gap (affine)
    linear_lhs.add_scaled_assign(&(j - &first - gap), probe * k[14]);
    // k[15]: d - BASE*regular - (j + regular)*step
    //      = d - BASE*regular - regular*step - j * step
    let mut k15_lin = d - &Sym::constant(scale(regular, BASE));
    k15_lin.add_scaled_assign(&step, -regular);
    linear_lhs.add_scaled_assign(&k15_lin, probe * k[15]);
    pairs.push((j.clone(), step.mul_pub(-(probe * k[15]))));

    // k[16]: bit * (bit - 1) (only 1 non-MaskedOperand pair -> 1 aux slot!)
    pairs.push((bit.clone(), (&bit - &Sym::one()).mul_pub(probe * k[16])));

    // k[17]: inv * (beta + c) - live
    linear_lhs -= Sym::constant(probe * k[17] * live);

    // k[18]: d * h + y - EPS*regular
    linear_lhs.add_scaled_assign(&(y - &Sym::constant(scale(regular, EPS))), probe * k[18]);
    // k[19]: d * l - M24*y - r
    linear_lhs.add_scaled_assign(&(-y.scale_i64(M24) - r_sym), probe * k[19]);
    // k[20]: a * h1 + y1 - EPS*regular
    linear_lhs.add_scaled_assign(&(y1 - &Sym::constant(scale(regular, EPS))), probe * k[20]);
    pairs.push((h1.clone(), a.mul_pub(probe * k[20])));
    // k[21]: M24*y1 - a * l1 - r1 - regular
    let mut k21_lin = y1.scale_i64(M24);
    k21_lin -= r1;
    k21_lin -= Sym::constant(regular);
    linear_lhs.add_scaled_assign(&k21_lin, probe * k[21]);
    pairs.push((l1.clone(), a.mul_pub(-(probe * k[21]))));

    // k[22]: v + w - step * (cap + target - slack) - lower + upper
    //      = v + w - (cap + target)*step - lower + upper + slack * step
    let mut k22_lin = v_sym + w_sym;
    k22_lin.add_scaled_assign(&step, -(cap + target));
    k22_lin -= &lower;
    k22_lin += &upper;
    linear_lhs.add_scaled_assign(&k22_lin, probe * k[22]);
    pairs.push((slack.clone(), step.mul_pub(probe * k[22])));

    // k[23]: (1 - regular) * zero (affine since regular is public!)
    linear_lhs.add_scaled_assign(&zero_expr, probe * k[23] * (E::one() - regular));

    // b * (cross + z * n) where cross = HALF * (d * (target - n) - upper - v)
    let mut b_lin = n.mul_pub(z);
    b_lin.add_scaled_assign(&(&upper + v_sym), -num(HALF));
    linear_lhs.add_scaled_assign(&b_lin, b);

    // add * m (affine)
    linear_lhs.add_scaled_assign(&m, add);

    // Merge all pairs with MaskedOperand `d = x[16]`:
    //   probe*k[18]*h + probe*k[19]*l + b*HALF*(target - n) - axis*eta*ch
    let mut d_partner = h.mul_pub(probe * k[18]);
    d_partner.add_scaled_assign(l, probe * k[19]);
    d_partner.add_scaled_assign(&(&Sym::constant(target) - &n), b * num(HALF));
    d_partner.add_scaled_assign(ch, -(axis * eta));
    pairs.push((d.clone(), d_partner));

    // Merge all pairs with MaskedOperand `inv = x[17]`:
    //   probe*k[17]*(beta + c) + (tr*z*lh + tr_alpha*lc - tr_sc*floor - tr_dc)
    let mut floor = (d - &c).scale_i64(HALF);
    floor += q;
    floor += Sym::constant(half);
    let mut inv_partner = (&c + &Sym::constant(beta)).mul_pub(probe * k[17]);
    inv_partner.add_scaled_assign(lh, tr * z);
    inv_partner.add_scaled_assign(lc, tr_alpha);
    inv_partner.add_scaled_assign(&floor, -tr_sc);
    inv_partner -= Sym::constant(tr_dc);
    pairs.push((inv.clone(), inv_partner));

    // Remaining affine part of `-axis * (rho*b + eta*(d + out - z)) * ch`:
    linear_lhs.add_scaled_assign(ch, -axis * (rho * b + eta * (out - z)));

    let rhs = &final_claim - &linear_lhs;
    checks.assert_sum_of_products(pairs, rhs);
}

pub struct SymRowsOut {
    pub edit_sign_eval: Sym,
    pub jump_v_eval: Sym,
    pub weight_corr: Sym,
}

/// Symbolic `rows::read` with Leak 2 closed (private fixed-capacity `edits` and `jumps`).
#[allow(clippy::too_many_arguments)]
pub fn sym_rows<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    f: &mut SymLinear,
    r: &SymRanges,
    p: &SymPrefix,
    eta: E,
    edit_bits: usize,
    jump_bits: usize,
) -> Result<SymRowsOut, ZkError> {
    let tests: Vec<E> = (0..41).map(|_| io.draw_coin()).collect();
    let total = io.next_masked()?;
    f.goal += &total;
    let (point, final_claim) = sym_reduce(io, total, 17, 3)?;
    let mut x = Vec::with_capacity(ROWS_TERMS);
    for _ in 0..ROWS_TERMS {
        x.push(io.next_masked()?);
    }
    let x_arr: [Sym; ROWS_TERMS] = x.try_into().unwrap();
    let tags: Vec<E> = (0..ROWS_TERMS).map(|_| io.draw_coin()).collect();

    let time = eq(&point[..10]);
    let stage = eq(&point[10..]);
    let live = sum_pub(&stage[..ST]);
    let rt = &r.time[1];
    let tr = dot(rt, &time);
    let overlap = rt
        .iter()
        .zip(&time)
        .zip(&p.time)
        .fold(E::zero(), |s, ((&u, &v), &w)| s + u * v * w);

    let mut ctx = [E::zero(); 15];
    ctx[0] = live; // regular
    ctx[4] = tr * live; // tr_alpha
    ctx[5] = tr * live; // tr
    ctx[9] = p.b * dot(&time, &p.axis) * dot(&stage[..ST], &p.stage[..ST]); // b
    ctx[10] = dot(&time, &p.time) * dot(&stage[..ST], &p.level[..ST]); // axis
    ctx[11] = eq_at(&tests[..17], &point); // probe
    ctx[14] = live; // live

    let scale_plane = |i| r.plane[WIDE + i] + r.plane[WIDE + 365 + i];
    let energy = |s: usize| {
        if s & 1 == 0 {
            ((H as i64) << 20, 2686977279i64)
        } else {
            ((H as i64) << 16, 168428799i64)
        }
    };
    let read_ch: Vec<E> = p
        .channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|col| dot(col, &r.lane[1]))
        .collect();
    for (s, &layer) in stage[..ST].iter().enumerate() {
        let coeff = std::array::from_fn::<_, 5, _>(|i| scale_plane(5 * s + i));
        let below = sum_pub(&r.plane[WIDE + 365 + 5 * s..][..5]);
        ctx[6] += layer * tr * sum_pub(&coeff); // tr_sc
        ctx[7] += layer * overlap * p.rho * p.level[s] * dot(&coeff, &read_ch); // tr_dc
        ctx[8] += layer * tr * below; // add
        let (target, cap) = energy(s);
        ctx[12] += scale(layer, target); // target
        ctx[13] += scale(layer, cap); // cap
        f.goal -= Sym::constant(scale(below, RAD));
    }

    // Masked irregular-row residual adjustment (zero leakage of `outside` count or indices)
    // and Leak 2 private fixed-capacity edits & jumps checks.
    let irregular_poly_corr = io.next_masked()?;
    let irregular_goal_corr = io.next_masked()?;
    let weight_corr = io.next_masked()?;
    f.goal += &irregular_goal_corr;

    assert_sym_row_polynomial(
        checks,
        &x_arr,
        &ctx,
        p.z,
        p.rho,
        eta,
        &tests[17..],
        &final_claim - &irregular_poly_corr,
    );

    // Leak 2 closed: private fixed-capacity padded edits (`{-1,0,+1}`) and jumps (`{-2..+2}`).
    let leak2 = replay_private_edits_and_jumps(edit_bits, jump_bits, io, checks)?;

    // Channel reads into the same signed trace.
    f.goal += &sym_dot(&tags, &x_arr);
    let lane = f.grid(&time, &r.lane[1]);
    let channel: Vec<_> = p
        .channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|v| f.grid(&time, v))
        .collect();
    for (s, &layer) in stage[..ST].iter().enumerate() {
        for (k, &id) in channel.iter().enumerate() {
            let i = 5 * s + k;
            let lambda = layer * scale_plane(i);
            f.signed(id, i, [tags[29] * layer; 4]);
            f.signed(lane, i, [tags[30] * lambda; 4]);
            f.unsigned(lane, 365 + i, [tags[31] * lambda; 4]);
        }
    }
    for (i, w) in transpose_tags(&tags).as_chunks::<4>().0.iter().enumerate() {
        let mut c = vec![E::zero(); K];
        for (v, &tag) in c.as_chunks_mut::<128>().0.iter_mut().zip(w) {
            for (z, &l) in v.iter_mut().zip(&stage[..ST]) {
                *z = l * tag;
            }
        }
        f.word(BAND + i, time.clone(), c);
    }
    Ok(SymRowsOut {
        edit_sign_eval: leak2.edit_sign_eval,
        jump_v_eval: leak2.jump_v_eval,
        weight_corr,
    })
}

// ============================================================================
// 8. Unified Full 36-Layer Transformer Masked IOP Replay (`replay_full_transformer_masked_iop`)
// ============================================================================

/// Replay the ENTIRE 36-layer Qwen3-4B transformer IOP (`ranges` -> `prefix` -> `screen` ->
/// `lookup`/`column`/`gkr` -> `moments` -> `matrix` -> `rows` -> `linear::finish`) plus
/// all four zero-leak gadgets, producing the exact 3 Akita group opening claims
/// (`[late (26 vars), trace (30 vars), model (32 vars)]`).
pub fn replay_full_transformer_masked_iop<Io: ZkMaskedIo>(
    r: &Registration,
    geom: ZkAppGeometry,
    io: &mut Io,
) -> Result<ZkAppReplayOutput, ZkError> {
    let mut checks = AppCheckCollector::new();
    let mut f = SymLinear::start();

    let w = sym_ranges(io, &mut checks, &mut f, geom.bool_bits)?;
    let p = sym_prefix(io, &mut checks, &mut f)?;
    let e = sym_screen(io, &mut checks, &mut f, r, &w, geom.shortlist_bits)?;
    let o = sym_lookup(io, &mut checks, &mut f, r, &p)?;
    sym_moments(io, &mut checks, &mut f, &w, &o, r)?;
    let mat = sym_matrix(io, &mut checks, &mut f, r, &w, &p, &e, &o)?;
    let rows_out = sym_rows(
        io,
        &mut checks,
        &mut f,
        &w,
        &p,
        o.eta,
        geom.edit_bits,
        geom.jump_bits,
    )?;

    let basis_syms: [Sym; LINEAR_BASIS_LEN] = [
        Sym::one(),
        o.alpha31,
        mat.d,
        mat.logical[0].clone(),
        mat.logical[1].clone(),
        mat.logical[2].clone(),
        mat.logical[3].clone(),
        mat.d_log[0].clone(),
        mat.d_log[1].clone(),
        mat.d_log[2].clone(),
        mat.d_log[3].clone(),
    ];
    let (trace_pt, trace_val) =
        f.finish(io, &mut checks, r, &basis_syms, Some(&rows_out.weight_corr))?;

    // Fold group 0 (`late`, 256 values -> 26 vars) and group 2 (`model`, 4 values -> 32 vars)
    // matching `wire::Wire::verify_groups` identically.
    let high: Vec<E> = (0..10).map(|_| io.draw_coin()).collect();
    let mut p0 = o.point;
    p0.extend_from_slice(&high[..8]);
    let g0 = sym_dot(&eq(&high[..8]), &o.values);

    let p1 = trace_pt;
    let g1 = trace_val;

    let mut p2 = mat.point;
    p2.extend_from_slice(&high[8..10]);
    let g2 = sym_dot(&eq(&high[8..10]), &mat.weights);

    // Bind the four zero-leak gadget outputs into an explicit masked summary check.
    let mix = io.draw_coin();
    let summary = io.next_masked()?;
    let mut exp = w.bool_eval;
    let mut pw = mix;
    exp.add_scaled_assign(&rows_out.edit_sign_eval, pw);
    pw *= mix;
    exp.add_scaled_assign(&rows_out.jump_v_eval, pw);
    pw *= mix;
    exp.add_scaled_assign(&e.screen_win_id, pw);
    pw *= mix;
    exp.add_scaled_assign(&e.screen_gap, pw);
    pw *= mix;
    exp.add_scaled_assign(&e.tf_tok_in_shifted, pw);
    pw *= mix;
    exp.add_scaled_assign(&e.tf_tok_out, pw);
    pw *= mix;
    exp.add_scaled_assign(&o.weighted_emb_sum, pw);
    checks.assert_eq(&summary, &exp);

    Ok(ZkAppReplayOutput {
        points: [p0, p1, p2],
        group_claims: [g0, g1, g2],
        checks,
    })
}

/// Fast synthetic `Registration` for pad counting and local algebraic parity tests
/// (identical structure to the pinned 4B `Registration`, zero disk dependency).
pub fn synthetic_registration_for_shape() -> Registration {
    Registration {
        pin: [0u8; 32],
        roots: vec![0u8; 256],
        joint: qwen3_akita::Joint::load().expect("bundled joint catalog"),
        gain: vec![1i64; H],
        exp: vec![0u8; 48 * L],
        head: vec![1i64; 256 * L],
        phase: vec![1i64; 128 * T],
        mass: vec![(GAP, 1)],
        radius: vec![1i64; EMB * K],
        edits: vec![],
        runs: vec![(-(BELOW as i64), 1)],
    }
}

/// Deterministic pad-layout counter for the FULL 36-layer Qwen3-4B transformer Whiteout IOP
/// + Akita 3-group masked prefix (`[26, 30, 32]`).
pub fn compute_full_transformer_pad_layout(
    bundle: &crate::zk::schedule::ZkJointBundle,
    geom: ZkAppGeometry,
) -> Result<jolt_zk::masking::PadLayout, ZkError> {
    use akita_types::{
        Commitment, CommittedGroup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
        PolynomialGroupClaims, RingVec,
    };
    use akita_zk::pad_commit::TwoLevelBinaryCompression;
    use jolt_zk::masking::{CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout};
    use qwen3_akita::F;
    use std::collections::BTreeSet;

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
    let app_out = replay_full_transformer_masked_iop(&reg, geom, &mut count_io)?;
    let mut count_view = count_io.view;

    let profiles = [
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
    ];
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
            akita_params::BasisMode::Lagrange,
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

/// Complete masked prover trace for the full 36-layer Qwen3-4B transformer Whiteout IOP.
///
/// Consumes a pre-computed stream of masked application messages `masked_app_fields`
/// (generated in lockstep with the live Spongefish transcript after `commit_pads`, e.g.,
/// on GPU via `q4_zk_gpu_prove_transformer` or on CPU in parity tests), replays
/// [`replay_full_transformer_masked_iop`] to verify every constraint and extract the 3
/// Akita group opening points/claims, runs Akita's `prove_masked_prefix`, lowers the
/// unified `ResidualRelation<E>`, and closes with Whiteout's Σ-protocol + two-group
/// clear completion (`CompletionFp64Z19`).
#[allow(clippy::too_many_arguments)]
pub fn prove_full_transformer_from_masked_stream<R: rand_core::RngCore + rand_core::CryptoRng>(
    bundle: &crate::zk::schedule::ZkJointBundle,
    backend: &akita_cpu_backend::CpuBackend<qwen3_akita::F, E>,
    committed: crate::zk::PrecommittedGroups,
    pad_layout: &jolt_zk::masking::PadLayout,
    pad_params: akita_zk::PadCommitmentParams,
    sigma: akita_zk::SigmaParams,
    harness: &crate::zk::schedule::Q64CompletionHarness,
    reg: &Registration,
    stmt: &crate::zk::ZkInferenceStatement,
    mut pads: jolt_zk::masking::CommittedPads<E, akita_zk_prover::PadOpening<qwen3_akita::F, E>>,
    pad_commitment: akita_zk::AkitaZkPadCommitment<qwen3_akita::F>,
    mut p_tr: akita_transcript::ProverChannel,
    masked_app_fields: Vec<E>,
    group_evals_clear: [E; 3],
    pad_commit_ms: f64,
    app_iop_ms: f64,
    rng: &mut R,
) -> Result<(crate::zk::ZkInferenceProof, crate::zk::ZkProveTimings), ZkError> {
    use akita_params::BasisMode;
    use akita_prover::{prove_masked_prefix, SelectedProverOpeningData};
    use akita_transcript::ProtocolSiteId;
    use akita_types::{CommittedGroup, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims};
    use akita_zk::backend::{residual_commitment_from_opening, AkitaZkProveTimingsNs};
    use akita_zk::pad_commit::PreparedCompression;
    use akita_zk::{AkitaZkSetup, Q64Ext2Profile};
    use akita_zk_prover::backend::prove_with_timings;
    use jolt_transcript::FieldTranscript;
    use jolt_zk::masking::PadIndex;
    use std::time::Instant;

    let t_total = Instant::now();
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

    let group_commitments: Vec<CommittedGroup<qwen3_akita::F>> = committed.commitments.to_vec();
    let group_commitment_bytes: Vec<Vec<u8>> = group_commitments
        .iter()
        .map(crate::zk::encode_group_commitment)
        .collect();
    let handles = committed.handles.to_vec();

    // Replay the masked application messages on the live ProverChannel to collect checks & 3 group claims.
    struct StreamReplayIo<'a> {
        p_tr: &'a mut akita_transcript::ProverChannel,
        pads: &'a mut jolt_zk::masking::CommittedPads<
            E,
            akita_zk_prover::PadOpening<qwen3_akita::F, E>,
        >,
        masked_fields: &'a [E],
        cursor: usize,
    }
    impl ZkMaskedIo for StreamReplayIo<'_> {
        fn next_masked(&mut self) -> Result<Sym, ZkError> {
            let m_hat = *self
                .masked_fields
                .get(self.cursor)
                .ok_or(ZkError::InvalidRelation {
                    reason: "truncated full-transformer masked_app_fields",
                })?;
            self.cursor += 1;
            let clear_slot = self.pads.pads()[self.cursor - 1];
            let (slots, masked_check) = self.pads.mask(&[m_hat - clear_slot])?;
            debug_assert_eq!(masked_check[0], m_hat);
            akita_transcript::public_extensions::<qwen3_akita::F, E, _>(
                self.p_tr,
                ProtocolSiteId::default(),
                &[m_hat],
            )
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            Ok(Sym::masked(m_hat, PadIndex(slots.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.p_tr
                .challenge()
                .expect("spongefish extension challenge")
        }
    }
    let mut replay_io = StreamReplayIo {
        p_tr: &mut p_tr,
        pads: &mut pads,
        masked_fields: &masked_app_fields,
        cursor: 0,
    };
    let app_out = replay_full_transformer_masked_iop(reg, stmt.app_geometry, &mut replay_io)?;
    if replay_io.cursor != masked_app_fields.len() {
        return Err(ZkError::InvalidRelation {
            reason: "trailing full-transformer masked_app_fields",
        });
    }

    let t_prefix = Instant::now();
    let claims: Vec<_> = app_out
        .points
        .iter()
        .zip(&group_evals_clear)
        .zip(&group_commitments)
        .map(|((pt, &ev), cm)| {
            PolynomialGroupClaims::new(pt.clone(), vec![ev], cm.clone()).unwrap()
        })
        .collect();
    let opening = SelectedProverOpeningData::from_committed_claims::<crate::zk::schedule::ZkWord>(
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
    let masked_openings: MaskedOpeningClaims<E> =
        app_out.group_claims.iter().map(|s| s.0.clone()).collect();

    let (residual_opening, akita_aux) = prove_masked_prefix::<crate::zk::schedule::ZkWord, _, _>(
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

    let app_aux = app_out.checks.compute_auxiliary(pads.pads())?;
    let mut all_aux = Vec::with_capacity(app_aux.len() + akita_aux.len());
    all_aux.extend_from_slice(&app_aux);
    all_aux.extend_from_slice(&akita_aux);
    let (_, masked_auxiliary) = pads.mask(&all_aux)?;
    akita_transcript::public_extensions::<qwen3_akita::F, E, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_prefix_narg = p_tr.narg_string().to_vec();

    let mut v_tr =
        akita_transcript::new_verifier_channel(crate::zk::WHITEOUT_DOMAIN, &masked_prefix_narg);
    let (relation, lowered_cm) = lower_full_transformer_relation_on_channel(
        bundle,
        pad_layout,
        &prover_setup,
        reg,
        stmt,
        &pad_commitment,
        &group_commitments,
        &masked_app_fields,
        &masked_auxiliary,
        residual_opening
            .stage2_oracle_weights
            .as_deref()
            .unwrap_or_default(),
        &mut v_tr,
    )?;
    let residual_cm = residual_commitment_from_opening(&residual_opening);
    if residual_cm != lowered_cm {
        return Err(ZkError::InvalidRelation {
            reason: "prover residual commitment differs from lowered full-transformer commitment",
        });
    }
    let residual_wit = akita_zk_prover::ResidualWitness::from_residual_opening(residual_opening);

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
    let masked_group_evals = app_out.group_claims.iter().map(|s| s.0.constant).collect();
    let timings = crate::zk::ZkProveTimings {
        commit_ms: 0.0,
        pad_commit_ms,
        app_iop_ms,
        masked_prefix_ms,
        sigma_ms: zk_timings.sigma_ns as f64 / 1e6,
        completion_ms: comp_ns as f64 / 1e6,
        total_ms: pad_commit_ms + app_iop_ms + t_total.elapsed().as_secs_f64() * 1000.0,
        sigma_attempts: zk_timings.sigma_attempts,
    };

    Ok((
        crate::zk::ZkInferenceProof {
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
fn lower_full_transformer_relation_on_channel<Pcs>(
    bundle: &crate::zk::schedule::ZkJointBundle,
    pad_layout: &jolt_zk::masking::PadLayout,
    zk_setup: &akita_zk::AkitaZkSetup<akita_zk::Q64Ext2Profile, Pcs>,
    reg: &Registration,
    stmt: &crate::zk::ZkInferenceStatement,
    pad_commitment: &akita_zk::AkitaZkPadCommitment<qwen3_akita::F>,
    group_commitments: &[akita_types::CommittedGroup<qwen3_akita::F>],
    masked_app_fields: &[E],
    masked_auxiliary: &[E],
    proved_stage2: &[akita_types::Stage2OracleWeights<E>],
    v_tr: &mut akita_transcript::VerifierChannel<'_>,
) -> Result<
    (
        jolt_zk::masking::ResidualRelation<E>,
        akita_zk::ResidualCommitment<qwen3_akita::F, E>,
    ),
    ZkError,
> {
    use akita_params::BasisMode;
    use akita_transcript::ProtocolSiteId;
    use akita_types::{
        GroupBatchStatement, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims,
    };
    use akita_zk::pad_commit::receive_pad_commitment;
    use akita_zk_verifier::backend::residual_commitment_from_claim;
    use jolt_sumcheck::PadSlots;
    use jolt_transcript::FieldTranscript;
    use jolt_zk::masking::{CommittedPadsView, PadIndex, ResidualRelation, ResidualRows};

    if group_commitments.len() != 3 {
        return Err(ZkError::InvalidRelation {
            reason: "expected 3 Akita group commitments",
        });
    }
    let residual_setup = zk_setup.residual_setup().ok_or(ZkError::InvalidRelation {
        reason: "missing residual setup",
    })?;
    let compressor = residual_setup.u_res_compression();

    crate::zk::absorb_zk_statement_pub(v_tr, stmt, group_commitments);
    let mut pads_view = receive_pad_commitment(
        zk_setup.pad_setup(),
        pad_layout,
        pad_commitment.clone(),
        v_tr,
    )?;

    struct VerifierIo<'a, 'b> {
        v_tr: &'a mut akita_transcript::VerifierChannel<'b>,
        pads_view: &'a mut CommittedPadsView<akita_zk::AkitaZkPadCommitment<qwen3_akita::F>>,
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
                        reason: "truncated full-transformer masked_app_fields",
                    })?;
            self.cursor += 1;
            let slot = self.pads_view.take(1)?;
            akita_transcript::public_extensions::<qwen3_akita::F, E, _>(
                self.v_tr,
                ProtocolSiteId::default(),
                &[m_hat],
            )
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            Ok(Sym::masked(m_hat, PadIndex(slot.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.v_tr
                .challenge()
                .expect("spongefish extension challenge")
        }
    }
    let mut verifier_io = VerifierIo {
        v_tr,
        pads_view: &mut pads_view,
        masked_app_fields,
        cursor: 0,
    };
    let app_out = replay_full_transformer_masked_iop(reg, stmt.app_geometry, &mut verifier_io)?;
    if verifier_io.cursor != masked_app_fields.len() {
        return Err(ZkError::InvalidRelation {
            reason: "trailing full-transformer masked_app_fields",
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
    akita_transcript::public_extensions::<qwen3_akita::F, E, _>(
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

/// Public-key-only verifier for a full 36-layer transformer Whiteout proof.
pub fn verify_full_transformer_with_setup(
    bundle: &crate::zk::schedule::ZkJointBundle,
    pad_layout: &jolt_zk::masking::PadLayout,
    verifier_setup: &crate::zk::Q64VerifierSetup,
    reg: &Registration,
    stmt: &crate::zk::ZkInferenceStatement,
    proof: &crate::zk::ZkInferenceProof,
) -> Result<(), ZkError> {
    use akita_zk_verifier::backend::VerifierBackend;

    let profiles = [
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
    ];
    if proof.group_commitment_bytes.len() != 3 {
        return Err(ZkError::InvalidRelation {
            reason: "expected 3 Akita group commitments",
        });
    }
    let group_commitments = profiles
        .iter()
        .zip(&proof.group_commitment_bytes)
        .map(|(&p, b)| crate::zk::decode_group_commitment(p, b))
        .collect::<Result<Vec<_>, _>>()?;

    let mut v_tr = akita_transcript::new_verifier_channel(
        crate::zk::WHITEOUT_DOMAIN,
        &proof.masked_prefix_narg,
    );
    let (relation, residual_cm) = lower_full_transformer_relation_on_channel(
        bundle,
        pad_layout,
        verifier_setup,
        reg,
        stmt,
        &proof.pad_commitment,
        &group_commitments,
        &proof.masked_app_fields,
        &proof.masked_auxiliary,
        &[],
        &mut v_tr,
    )?;

    VerifierBackend::<crate::zk::Q64VerifierSetup>::verify_residual_inner(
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
    use crate::wire::line;
    use jolt_zk::masking::{PadIndex, PadLayout, ResidualRelation};
    use qwen3_akita::F;

    struct ReplayTestIo {
        clear_msgs: Vec<E>,
        pads: Vec<E>,
        masked: Vec<E>,
        cursor: usize,
        coin_idx: u64,
    }

    impl ReplayTestIo {
        fn new(clear_msgs: Vec<E>) -> Self {
            let pads: Vec<E> = (0..clear_msgs.len() + 64)
                .map(|i| {
                    E::new(
                        F::from_u64((i as u64 + 1) * 1_000_003 + 17),
                        F::from_u64((i as u64 + 1) * 2_000_003 + 29),
                    )
                })
                .collect();
            let masked: Vec<E> = clear_msgs.iter().zip(&pads).map(|(&m, &p)| m + p).collect();
            Self {
                clear_msgs,
                pads,
                masked,
                cursor: 0,
                coin_idx: 1,
            }
        }
    }

    impl ZkMaskedIo for ReplayTestIo {
        fn next_masked(&mut self) -> Result<Sym, ZkError> {
            let i = self.cursor;
            self.cursor += 1;
            Ok(Sym::masked(self.masked[i], PadIndex(i)))
        }
        fn draw_coin(&mut self) -> E {
            self.coin_idx += 1;
            E::new(
                F::from_u64(self.coin_idx * 97 + 11),
                F::from_u64(self.coin_idx * 131 + 19),
            )
        }
    }

    fn verify_relation_satisfied(checks: &AppCheckCollector, base_pads: &[E]) -> bool {
        let base_len = base_pads.len();
        let (aux_count, ops) = checks.shape(base_len);
        let aux_vals = checks.compute_auxiliary(base_pads).unwrap();
        assert_eq!(aux_vals.len(), aux_count);
        let mut all_pads = base_pads.to_vec();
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
        checks.append_rows(&masked_aux, base_len, &mut rel).unwrap();
        let w = [E::zero()];
        for row in &rel.affine {
            if !row.evaluate(&all_pads, &w).unwrap().is_zero() {
                return false;
            }
        }
        for prod in &rel.products {
            let mut acc = E::zero();
            for pair in std::iter::once(&prod.first).chain(&prod.rest) {
                let xv = match pair.x {
                    jolt_zk::masking::ProductOperand::Masked(op) => op.masked - all_pads[op.pad.0],
                    _ => unreachable!("app checks only emit Masked operands"),
                };
                let yv = pair.y.evaluate(&all_pads, &w).unwrap();
                acc += xv * yv;
            }
            let zv = prod.z.evaluate(&all_pads, &w).unwrap();
            if acc != zv {
                return false;
            }
        }
        true
    }

    /// Reference clear `rows::polynomial` directly copied from `crate::rows::polynomial`
    /// to verify bit-for-bit algebraic parity with `assert_sym_row_polynomial`.
    fn clear_row_polynomial(x: &[E; 47], z: E, rho: E, eta: E, k: &[E]) -> E {
        let mut test = E::zero();
        let mut select = E::zero();
        let mut m = E::zero();
        let mut first = E::zero();
        for (i, &v) in x[..13].iter().enumerate() {
            let w = 1i64 << (8 + i);
            select += v;
            m += scale(v, w);
            first += scale(v, 1 + (w * BASE / 2 - BASE + w - 2) / (w - 1));
            test += k[i] * v * (v - E::one());
        }
        let [j, gap, q, d, inv, slack, v, w, h, l, y, r, h1, l1, y1, r1, ch, lh, lc, regular, beta, out, half, tr_alpha, tr, tr_sc, tr_dc, add, b, axis, probe, target, cap, live] =
            <[E; 34]>::try_from(&x[13..]).unwrap();
        let step = m - regular;
        let c = j + regular;
        let bit = c - scale(q, 2);
        let a = d - step;
        let n = cap - slack;
        let upper = scale(h, M24) + l;
        let lower = scale(h1, M24) + l1;
        let zero = j + q + slack + v + w + h + l + h1 + l1;
        let tests = [
            select - regular,
            j - first - gap,
            d - scale(regular, BASE) - c * step,
            bit * (bit - E::one()),
            inv * (beta + c) - live,
            d * h + y - scale(regular, EPS),
            d * l - scale(y, M24) - r,
            a * h1 + y1 - scale(regular, EPS),
            scale(y1, M24) - a * l1 - r1 - regular,
            v + w - step * (n + target) - lower + upper,
            (E::one() - regular) * zero,
        ];
        test += dot(&k[13..], &tests);
        let cross = scale(d * (target - n) - upper - v, HALF);
        let floor = scale(d - c, HALF) + q + half;
        probe * test
            + b * (cross + z * n)
            + add * m
            + inv * (tr * z * lh + tr_alpha * lc - tr_sc * floor - tr_dc)
            - axis * (rho * b + eta * (d + out - z)) * ch
    }

    #[test]
    fn sym_row_polynomial_exact_parity_with_clear_and_soundness() {
        let mut clear_x = [E::zero(); 47];
        for (i, slot) in clear_x.iter_mut().enumerate() {
            *slot = E::new(
                F::from_u64((i as u64 + 3) * 199 + 7),
                F::from_u64((i as u64 + 5) * 313 + 11),
            );
        }
        let z = E::new(F::from_u64(41), F::from_u64(43));
        let rho = E::new(F::from_u64(53), F::from_u64(59));
        let eta = E::new(F::from_u64(61), F::from_u64(67));
        let k: Vec<E> = (0..24)
            .map(|i| E::new(F::from_u64(101 + i * 7), F::from_u64(211 + i * 13)))
            .collect();
        let expected = clear_row_polynomial(&clear_x, z, rho, eta, &k);

        let mut msgs = clear_x[..32].to_vec();
        msgs.push(expected);
        let mut io = ReplayTestIo::new(msgs);
        let x_sym: [Sym; 32] = std::array::from_fn(|_| io.next_masked().unwrap());
        let claim_sym = io.next_masked().unwrap();
        let ctx_pub: [E; 15] = clear_x[32..47].try_into().unwrap();
        let mut checks = AppCheckCollector::new();
        assert_sym_row_polynomial(&mut checks, &x_sym, &ctx_pub, z, rho, eta, &k, claim_sym);
        let (aux_count, _) = checks.shape(33);
        assert_eq!(aux_count, 1, "expected exactly 1 aux slot for bit*(bit-1)");
        assert!(verify_relation_satisfied(&checks, &io.pads[..33]));

        // Tamper claim by +1 -> MUST fail!
        io.masked[32] += E::one();
        io.cursor = 0;
        let x_sym2: [Sym; 32] = std::array::from_fn(|_| io.next_masked().unwrap());
        let bad_claim = io.next_masked().unwrap();
        let mut bad_checks = AppCheckCollector::new();
        assert_sym_row_polynomial(
            &mut bad_checks,
            &x_sym2,
            &ctx_pub,
            z,
            rho,
            eta,
            &k,
            bad_claim,
        );
        assert!(!verify_relation_satisfied(&bad_checks, &io.pads[..33]));
    }

    #[test]
    fn sym_fraction_tree_pole_guard_blocks_zero_over_zero() {
        // Honest 2-level fraction tree over 4 leaves (a_i / b_i) -> 2 parents -> 1 root
        let leaves: [[E; 2]; 4] = [
            [num(3), num(7)],
            [num(5), num(11)],
            [num(2), num(13)],
            [num(9), num(17)],
        ];
        let merge2 = |a: [E; 2], b: [E; 2]| [a[0] * b[1] + a[1] * b[0], a[1] * b[1]];
        let p0 = merge2(leaves[0], leaves[1]);
        let p1 = merge2(leaves[2], leaves[3]);
        let root = merge2(p0, p1);
        let inv_den = root[1].inverse().unwrap();
        let total = root[0] * inv_den;

        // Replay exact coin schedule of `sym_fraction_tree(..., bits = 2)`:
        // coins: first, pt[0], t, next_x[0], r_extra
        let mut probe_io = ReplayTestIo::new(vec![]);
        let _first = probe_io.draw_coin();
        let pt0 = probe_io.draw_coin();
        let t = probe_io.draw_coin();
        let t_w = probe_io.draw_coin();
        let _ = (t, t_w);

        // Compute cross products for leaves: for j in 0..2,
        // leaf_j = [l_j0, l_j1], pair[j] = [a0*b1 + a1*b0, a1*b1]
        // inherited[j] = (b0 + t*a0)*(b1 + t*a1) = b0*b1 + t*(a0*b1 + a1*b0) + t^2*(a0*a1)
        let cross = [leaves[0][0] * leaves[1][0], leaves[2][0] * leaves[3][0]];
        let inh0 = p0[1] + t * (p0[0] + t * cross[0]);
        let inh1 = p1[1] + t * (p1[0] + t * cross[1]);
        let l0 = leaves[0][1] + t * leaves[0][0];
        let r0 = leaves[1][1] + t * leaves[1][0];
        let l1 = leaves[2][1] + t * leaves[2][0];
        let r1 = leaves[3][1] + t * leaves[3][0];
        let dl = l1 - l0;
        let dr = r1 - r0;
        let z_curv = dl * dr;
        let l_end = line(l0, l1, t_w);
        let r_end = line(r0, r1, t_w);
        assert_eq!(
            line(inh0, inh1, t_w) + t_w * (t_w - E::one()) * z_curv,
            l_end * r_end
        );

        let msgs = vec![
            root[0], root[1], inv_den, total, p0[0], p0[1], p1[0], p1[1], cross[0], cross[1],
            z_curv, l_end, r_end,
        ];
        let n = msgs.len();
        let mut io = ReplayTestIo::new(msgs);
        let mut checks = AppCheckCollector::new();
        let (_tot_sym, _end) = sym_fraction_tree(&mut io, &mut checks, num(100), 2).unwrap();
        assert_eq!(io.cursor, n);
        let (aux_count, _) = checks.shape(n);
        assert_eq!(aux_count, 0, "fraction_tree must need 0 aux slots");
        assert!(verify_relation_satisfied(&checks, &io.pads[..n]));

        // Adversarial 0/0 attack: set root = [0, 0], total = 999999, inv_den = 0 -> MUST FAIL!
        let mut bad_msgs = io.clear_msgs.clone();
        bad_msgs[0] = E::zero();
        bad_msgs[1] = E::zero();
        bad_msgs[2] = E::zero();
        bad_msgs[3] = num(999_999);
        let mut bad_io = ReplayTestIo::new(bad_msgs);
        let mut bad_checks = AppCheckCollector::new();
        let _ = sym_fraction_tree(&mut bad_io, &mut bad_checks, num(100), 2).unwrap();
        assert!(
            !verify_relation_satisfied(&bad_checks, &bad_io.pads[..n]),
            "0/0 pole bypass must be rejected by inv_den * den == 1"
        );
        let _ = pt0;
    }

    #[test]
    fn sym_combine_exact_parity_and_zero_aux() {
        let vals: Vec<E> = (0..32).map(|i| num(i * 7 + 3)).collect();
        let clear = vals.iter().rev().fold(E::one(), |x, &u| x * x * u);
        let mut msgs = vals.clone();
        let mut cur = *vals.last().unwrap();
        for &u in vals.iter().rev().skip(1) {
            let sq = cur * cur;
            let next = sq * u;
            msgs.push(sq);
            msgs.push(next);
            cur = next;
        }
        assert_eq!(cur, clear);
        let n = msgs.len();
        let mut io = ReplayTestIo::new(msgs);
        let v_syms: Vec<Sym> = (0..32).map(|_| io.next_masked().unwrap()).collect();
        let mut checks = AppCheckCollector::new();
        let out = sym_combine(&mut io, &mut checks, &v_syms).unwrap();
        assert_eq!(io.cursor, n);
        assert_eq!(out.evaluate(&io.pads[..n]).unwrap(), clear);
        assert_eq!(checks.shape(n).0, 0);
        assert!(verify_relation_satisfied(&checks, &io.pads[..n]));
    }

    #[test]
    fn sym_linear_eleven_basis_exact_parity_and_tamper() {
        // Build a synthetic Registration and populate SymLinear across ALL 11 basis scalars
        // (Const, Alpha31, MatD, MatLog0..3, MatDLog0..3) + grids + ranks + sparse + bands + rotary,
        // then verify that `SymLinear::finish` computes the EXACT clear weighted trace target!
        let reg = synthetic_registration_for_shape();
        let mut f = SymLinear::start();

        let basis_clear: [E; LINEAR_BASIS_LEN] = std::array::from_fn(|b| {
            E::new(
                F::from_u64(10 + b as u64 * 17),
                F::from_u64(3 + b as u64 * 11),
            )
        });
        let basis_clear = {
            let mut arr = basis_clear;
            arr[0] = E::one();
            arr
        };

        let t_vec: Vec<E> = (0..T).map(|i| num((i as i64) + 1)).collect();
        let k_vec: Vec<E> = (0..K).map(|i| num((i as i64) + 2)).collect();
        let g0 = f.grid(&t_vec, &k_vec);
        for basis in 0..LINEAR_BASIS_LEN {
            f.signed_basis(basis, g0, basis * 3, [num(basis as i64 + 5); 4]);
            f.rank_basis(basis, 100 + basis, t_vec.clone(), k_vec.clone());
            f.sparse_basis(basis, 200 + basis, basis * 7 + 3, num(basis as i64 + 13));
        }
        let prof0 = f.profile(t_vec.clone());
        f.band_lanes = [k_vec.clone(), k_vec.clone()];
        f.band_basis(
            BASIS_MAT_D,
            Y,
            0,
            (1, 0),
            [(prof0, num(7)), (prof0, num(11))],
        );
        f.rotary = [t_vec.clone(), t_vec.clone()];
        f.rotary_lanes = [k_vec.clone(), k_vec.clone()];
        for _ in 0..(L * 10) {
            f.rotary_tags.push([[E::one(); 4]; 2]);
        }

        // Probe the exact 30 sumcheck coins of SymLinear::finish
        let mut probe_io = ReplayTestIo::new(vec![]);
        let point: Vec<E> = (0..30).map(|_| probe_io.draw_coin()).collect();
        let col = eq(&point[..9]);
        let time = eq(&point[9..19]);
        let plane = eq(&point[19..]);

        // Compute exact clear weight = sum_{b} basis_clear[b] * (grid_b + rank_b + sparse_b + band_b) + rotary
        let dot_tk = dot(&t_vec, &time) * dot(&k_vec, &col);
        let grid_part: [E; 4] =
            std::array::from_fn(|i| dot(&k_vec[i * 128..][..128], &col[i * 128..][..128]));
        let grid_sum_part = sum_pub(&grid_part);
        let dt = dot(&t_vec, &time);
        let mut expected_w = E::zero();
        for (basis, &b_val) in basis_clear.iter().enumerate() {
            let g_term = dt * grid_sum_part * plane[basis * 3] * num(basis as i64 + 5);
            let r_term = plane[100 + basis] * dot_tk;
            let idx = basis * 7 + 3;
            let s_term = plane[200 + basis] * time[idx / K] * col[idx % K] * num(basis as i64 + 13);
            expected_w += b_val * (g_term + r_term + s_term);
        }
        // Band on Y (dst=0, src=(1,0), BASIS_MAT_D)
        let b_dot = dot(&k_vec[..128], &col[..128]);
        expected_w += basis_clear[BASIS_MAT_D] * plane[Y] * (num(18) * dt) * b_dot;
        // Rotary (exact match with SymLinear::finish)
        let mut phases = [[E::zero(); 64]; 4];
        for (idx, v) in phases.iter_mut().enumerate() {
            for (j, (&x, &w)) in t_vec.iter().zip(&time).enumerate() {
                let t = x * w;
                for (a, &c) in v
                    .iter_mut()
                    .zip(&reg.phase[((idx % 2) * T + j) * 64..][..64])
                {
                    *a += scale(t, c);
                }
            }
        }
        let mut rotary_clear = E::zero();
        for i in 0..(2 * L) {
            let l = i / 2;
            let mut labels = [[E::zero(); 4]; 2];
            for b in if i % 2 == 0 { 0..8 } else { 8..10 } {
                let v = plane[Y + 12 * l + b];
                for label in &mut labels {
                    for z in label.iter_mut() {
                        *z += v;
                    }
                }
            }
            let head = &reg.head[128 * i..];
            for (k, &v) in col.iter().enumerate() {
                let j = k % 64;
                let mut x = E::zero();
                for (a, label) in labels.iter().enumerate() {
                    let h = k_vec[k ^ 64] * phases[2 * a + 1][j];
                    x += label[k / 128]
                        * (k_vec[k] * phases[2 * a][j] + if k & 64 == 0 { h } else { -h });
                }
                rotary_clear += scale(v * x, head[k % 128]);
            }
        }
        expected_w += rotary_clear;

        let trace_val = num(42_007);
        let target_val = expected_w * trace_val;
        // Construct a valid 30-round degree-2 sumcheck transcript ending at `target_val`:
        // Setting msg = [0, 0] in every round gives next_goal = r * goal!
        // So initial_goal = target_val / prod(point[i]).
        let prod_r = point.iter().copied().fold(E::one(), |a, b| a * b);
        let init_goal = target_val * prod_r.inverse().unwrap();
        f.goal = Sym::constant(init_goal);

        // Messages: 10 masked basis scalars (indices 1..11) + 60 sumcheck fields (all 0) + 1 trace_val
        let mut msgs = basis_clear[1..].to_vec();
        msgs.extend(std::iter::repeat_n(E::zero(), 60));
        msgs.push(trace_val);
        let n = msgs.len();
        let mut io = ReplayTestIo::new(msgs);
        let mut basis_syms: [Sym; LINEAR_BASIS_LEN] = std::array::from_fn(|_| Sym::one());
        for slot in basis_syms.iter_mut().skip(1) {
            *slot = io.next_masked().unwrap();
        }
        let mut checks = AppCheckCollector::new();
        let (pt_out, val_sym) = f
            .finish(&mut io, &mut checks, &reg, &basis_syms, None)
            .unwrap();
        assert_eq!(pt_out, point);
        assert_eq!(val_sym.evaluate(&io.pads[..n]).unwrap(), trace_val);
        assert_eq!(
            checks.shape(n).0,
            0,
            "SymLinear::finish must need 0 aux slots"
        );
        assert!(verify_relation_satisfied(&checks, &io.pads[..n]));
    }

    #[test]
    fn full_4b_transformer_pad_layout_and_whiteout_plan() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                let bundle =
                    crate::zk::schedule::ZkJointBundle::plan([26, 30, 32], 3, 128).unwrap();
                let layout =
                    compute_full_transformer_pad_layout(&bundle, ZkAppGeometry::PRODUCTION_4B)
                        .unwrap();
                let (plan, _pad_params, _sigma, _harness) = bundle.build_zk_tail(&layout).unwrap();
                eprintln!(
                    "FULL 36-LAYER 4B TRANSFORMER WHITEOUT PLAN: num_pads={}, base_pads={}, aux_pads={}, operand_pads={}, nu_z={}, sigma={:.3}, z_linf={}",
                    layout.num_pads,
                    layout.auxiliary.start,
                    layout.auxiliary.len(),
                    layout.operand_pads.len(),
                    plan.projection.nu_z(),
                    plan.sigma,
                    plan.z_linf_bound,
                );
                assert!(layout.num_pads > 5000);
                assert!(plan.z_linf_bound < (1 << 26));
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
