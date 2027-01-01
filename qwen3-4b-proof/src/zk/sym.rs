//! Symbolic Whiteout algebraic IOP builder over `jolt_zk::masking` (`Q64Ext2Profile`).
//!
//! Every private field message `m_i` emitted by the prover is masked as
//! `m_hat_i = m_i + p_i` and represented symbolically as `Sym(AffineRow::masked(m_hat_i, pad_i))`.
//! All linear operations (sumcheck rounds, GKR `advance`, `Linear` accumulation) stay purely
//! affine in the committed pads. Nonlinear checks (`a * b == c`, multi-term products) are
//! lowered uniformly across all three domains:
//! - pad counting (`ShapePass`: exact `aux_count` and `operand_pads` under `OperandRule::MaskedSlot`),
//! - prover auxiliary generation (`compute_auxiliary`), and
//! - verifier lowering (`append_rows` into `ResidualRelation<E>`).

use crate::wire::{num, scale};
use jolt_field::{One, Zero};
use jolt_zk::masking::{
    AffineRow, MaskedOperand, PadIndex, ProductOperand, ProductPair, ProductRow, ResidualRelation,
    ZkError,
};
use qwen3_akita::E;
use std::collections::BTreeSet;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

/// Symbolic masked extension-field element `AffineRow<E>` over committed pads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sym(pub AffineRow<E>);

impl Sym {
    #[inline]
    pub fn zero() -> Self {
        Self(AffineRow::constant(E::zero()))
    }

    #[inline]
    pub fn one() -> Self {
        Self(AffineRow::constant(E::one()))
    }

    #[inline]
    pub fn constant(c: E) -> Self {
        Self(AffineRow::constant(c))
    }

    #[inline]
    pub fn num(x: i64) -> Self {
        Self(AffineRow::constant(num(x)))
    }

    #[inline]
    pub fn masked(masked_val: E, pad: PadIndex) -> Self {
        Self(AffineRow::masked(masked_val, pad))
    }

    #[inline]
    pub fn mul_pub(&self, coeff: E) -> Self {
        if coeff.is_zero() {
            Self::zero()
        } else if coeff == E::one() {
            self.clone()
        } else {
            Self(self.0.scale(coeff))
        }
    }

    #[inline]
    pub fn scale_i64(&self, k: i64) -> Self {
        self.mul_pub(num(k))
    }

    #[inline]
    pub fn add_scaled(&self, other: &Self, coeff: E) -> Self {
        if coeff.is_zero() {
            self.clone()
        } else {
            Self(self.0.add_scaled(&other.0, coeff))
        }
    }

    #[inline]
    pub fn add_scaled_assign(&mut self, other: &Self, coeff: E) {
        if !coeff.is_zero() {
            self.0 = self.0.add_scaled(&other.0, coeff);
        }
    }

    #[inline]
    pub fn evaluate(&self, pads: &[E]) -> Result<E, ZkError> {
        self.0.evaluate(pads, &[])
    }

    #[inline]
    pub fn as_masked_operand(&self) -> Option<MaskedOperand<E>> {
        self.0.as_masked_operand()
    }

    #[inline]
    pub fn is_constant(&self) -> bool {
        self.0.terms.is_empty()
    }
}

impl Add for Sym {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0.add_scaled(&rhs.0, E::one()))
    }
}

impl Add<&Sym> for Sym {
    type Output = Self;
    fn add(self, rhs: &Sym) -> Self {
        Self(self.0.add_scaled(&rhs.0, E::one()))
    }
}

impl Add<&Sym> for &Sym {
    type Output = Sym;
    fn add(self, rhs: &Sym) -> Sym {
        Sym(self.0.add_scaled(&rhs.0, E::one()))
    }
}

impl AddAssign<&Sym> for Sym {
    fn add_assign(&mut self, rhs: &Sym) {
        self.0 = self.0.add_scaled(&rhs.0, E::one());
    }
}

impl AddAssign<Sym> for Sym {
    fn add_assign(&mut self, rhs: Sym) {
        self.0 = self.0.add_scaled(&rhs.0, E::one());
    }
}

impl Sub for Sym {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.add_scaled(&rhs.0, -E::one()))
    }
}

impl Sub<&Sym> for Sym {
    type Output = Self;
    fn sub(self, rhs: &Sym) -> Self {
        Self(self.0.add_scaled(&rhs.0, -E::one()))
    }
}

impl Sub<&Sym> for &Sym {
    type Output = Sym;
    fn sub(self, rhs: &Sym) -> Sym {
        Sym(self.0.add_scaled(&rhs.0, -E::one()))
    }
}

impl SubAssign<&Sym> for Sym {
    fn sub_assign(&mut self, rhs: &Sym) {
        self.0 = self.0.add_scaled(&rhs.0, -E::one());
    }
}

impl SubAssign<Sym> for Sym {
    fn sub_assign(&mut self, rhs: Sym) {
        self.0 = self.0.add_scaled(&rhs.0, -E::one());
    }
}

impl Neg for Sym {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.scale(-E::one()))
    }
}

impl Neg for &Sym {
    type Output = Sym;
    fn neg(self) -> Sym {
        Sym(self.0.scale(-E::one()))
    }
}

/// Symbolic dot product `<public_weights, sym_values>`.
pub fn sym_dot(weights: &[E], values: &[Sym]) -> Sym {
    assert_eq!(weights.len(), values.len());
    let mut acc = Sym::zero();
    for (&w, v) in weights.iter().zip(values) {
        acc.add_scaled_assign(v, w);
    }
    acc
}

/// Symbolic affine line `a + (b - a) * t` with public challenge `t`.
pub fn sym_line(a: &Sym, b: &Sym, t: E) -> Sym {
    let mut out = a.mul_pub(E::one() - t);
    out.add_scaled_assign(b, t);
    out
}

/// Symbolic sumcheck round evaluation matching `crate::wire::evaluate` identically:
/// `a + r * (goal - 2*a) + r * (r - 1) * (b + (r + 1) * c)`.
pub fn sym_evaluate_sumcheck(goal: &Sym, msg: &[Sym; 3], r: E, degree: usize) -> Sym {
    let a = &msg[0];
    let b = &msg[1];
    let r_quad = r * (r - E::one());
    let mut out = goal.mul_pub(r);
    out.add_scaled_assign(a, E::one() - r - r);
    out.add_scaled_assign(b, r_quad);
    if degree == 3 {
        out.add_scaled_assign(&msg[2], r_quad * (r + E::one()));
    }
    out
}

/// Symbolic GKR weighted-coordinate advance matching `crate::gkr::advance` identically.
pub fn sym_advance_gkr(x: E, r: E, u: &Sym, z: &Sym, a: &Sym, b: E) -> (Sym, E) {
    let (h, t) = if x.is_zero() {
        (E::one(), E::one() - r)
    } else {
        (x, r)
    };
    let s = b * h;
    let mut next_a = a.mul_pub(t);
    next_a.add_scaled_assign(u, (h - t) * b);
    next_a.add_scaled_assign(z, s * r * (r - E::one()));
    (next_a, s)
}

/// Symbolic scale helper matching `crate::wire::scale`.
pub fn sym_scale_const(a: E, x: i64) -> Sym {
    Sym::constant(scale(a, x))
}

/// Recorded algebraic constraint from the application IOP.
#[derive(Clone, Debug)]
pub enum AppCheck {
    /// Linear check: `row == 0`.
    Zero(Sym),
    /// Multi-term bilinear product check: `sum_k (x_k * y_k) == z`.
    /// Each `(x_k, y_k)` is normalized under `OperandRule::MaskedSlot` during lowering:
    /// if neither `x_k` nor `y_k` is already a single `MaskedOperand` (or constant),
    /// one auxiliary slot is allocated to bind `x_k` as a single masked operand.
    Product { terms: Vec<(Sym, Sym)>, rhs: Sym },
}

/// Collector for all application-level masked algebraic checks.
#[derive(Clone, Debug, Default)]
pub struct AppCheckCollector {
    pub checks: Vec<AppCheck>,
}

impl AppCheckCollector {
    pub fn new() -> Self {
        Self { checks: Vec::new() }
    }

    /// Enforce `lhs == rhs` (affine).
    pub fn assert_eq(&mut self, lhs: &Sym, rhs: &Sym) {
        self.checks.push(AppCheck::Zero(lhs - rhs));
    }

    /// Enforce `expr == 0` (affine).
    pub fn assert_zero(&mut self, expr: Sym) {
        self.checks.push(AppCheck::Zero(expr));
    }

    /// Enforce `a * b == rhs`.
    pub fn assert_mul(&mut self, a: Sym, b: Sym, rhs: Sym) {
        self.checks.push(AppCheck::Product {
            terms: vec![(a, b)],
            rhs,
        });
    }

    /// Enforce `sum_k (a_k * b_k) == rhs` in one `ProductRow` (saving rows and `ConstOp`s).
    pub fn assert_sum_of_products(&mut self, terms: Vec<(Sym, Sym)>, rhs: Sym) {
        if terms.is_empty() {
            self.assert_zero(rhs);
        } else {
            self.checks.push(AppCheck::Product { terms, rhs });
        }
    }

    /// Count exact auxiliary pad slots and `operand_pads` required by `self.checks`
    /// starting from `aux_start`, under `OperandRule::MaskedSlot`.
    pub fn shape(&self, aux_start: usize) -> (usize, BTreeSet<PadIndex>) {
        let mut next_aux = aux_start;
        let mut operands = BTreeSet::new();
        for check in &self.checks {
            if let AppCheck::Product { terms, .. } = check {
                for (a, b) in terms {
                    if a.is_constant() || b.is_constant() {
                        continue;
                    }
                    if let Some(op) = a.as_masked_operand() {
                        operands.insert(op.pad);
                    } else if let Some(op) = b.as_masked_operand() {
                        operands.insert(op.pad);
                    } else {
                        let pad = PadIndex(next_aux);
                        next_aux += 1;
                        operands.insert(pad);
                    }
                }
            }
        }
        (next_aux - aux_start, operands)
    }

    /// Compute the prover's secret auxiliary field values (in exact slot order)
    /// for all defining slots allocated by `self.shape(...)`.
    pub fn compute_auxiliary(&self, base_pads: &[E]) -> Result<Vec<E>, ZkError> {
        let mut aux = Vec::new();
        for check in &self.checks {
            if let AppCheck::Product { terms, .. } = check {
                for (a, b) in terms {
                    if a.is_constant() || b.is_constant() {
                        continue;
                    }
                    if a.as_masked_operand().is_some() || b.as_masked_operand().is_some() {
                        continue;
                    }
                    aux.push(a.evaluate(base_pads)?);
                }
            }
        }
        Ok(aux)
    }

    /// Lower every check into `relation` using the verifier's masked auxiliary values
    /// starting at `aux_start`.
    pub fn append_rows(
        &self,
        masked_aux: &[E],
        aux_start: usize,
        relation: &mut ResidualRelation<E>,
    ) -> Result<usize, ZkError> {
        let mut aux_cursor = 0usize;
        for check in &self.checks {
            match check {
                AppCheck::Zero(sym) => relation.affine.push(sym.0.clone()),
                AppCheck::Product { terms, rhs } => {
                    let mut pairs = Vec::with_capacity(terms.len());
                    let mut linear_rhs = rhs.clone();
                    for (a, b) in terms {
                        if a.is_constant() {
                            linear_rhs.add_scaled_assign(b, -a.0.constant);
                            continue;
                        }
                        if b.is_constant() {
                            linear_rhs.add_scaled_assign(a, -b.0.constant);
                            continue;
                        }
                        if let Some(op) = a.as_masked_operand() {
                            pairs.push(ProductPair {
                                x: ProductOperand::Masked(op),
                                y: b.0.clone(),
                            });
                        } else if let Some(op) = b.as_masked_operand() {
                            pairs.push(ProductPair {
                                x: ProductOperand::Masked(op),
                                y: a.0.clone(),
                            });
                        } else {
                            let m_hat =
                                *masked_aux.get(aux_cursor).ok_or(ZkError::InvalidRelation {
                                    reason: "missing masked auxiliary slot for app product",
                                })?;
                            let pad = PadIndex(aux_start + aux_cursor);
                            aux_cursor += 1;
                            let op = MaskedOperand { masked: m_hat, pad };
                            // Defining row: (m_hat - p) - a == 0
                            relation
                                .affine
                                .push((Sym::masked(m_hat, pad) - a.clone()).0);
                            pairs.push(ProductPair {
                                x: ProductOperand::Masked(op),
                                y: b.0.clone(),
                            });
                        }
                    }
                    if pairs.is_empty() {
                        relation.affine.push(linear_rhs.0);
                    } else {
                        let first = pairs.remove(0);
                        relation.products.push(ProductRow {
                            first,
                            rest: pairs,
                            z: linear_rhs.0,
                        });
                    }
                }
            }
        }
        Ok(aux_cursor)
    }
}
