import Akita.MassPrices

/-! I0412. Joint fixed-point quantization of two independently constrained factors. -/
namespace Akita.ProductGrid
open Finset
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

def energy (x : I → ℝ) := ∑ i, (x i)^2
def inner (a x : I → ℝ) := ∑ i, a i * x i
def fit (x : I → ℝ) (t : ℝ) (a : I → ℝ) := ∑ i, (a i - t*x i)^2
def ray (y b : J → ℝ) (r : ℝ) := inner b y / (energy b + r)
def price (x : I → ℝ) (y : J → ℝ) (r s : ℝ) (a : I → ℝ) (b : J → ℝ) :=
  (∑ i, ∑ j, (x i * y j - a i * b j)^2) + r * energy a + s * energy b

/--
id: F2739
from: [I0412, E02846, E02848]
keywords: [outer product, Frobenius norm, regularization, scalar sufficient statistics]

Only two inner products and four energies are needed. -/
theorem expand (x a : I → ℝ) (y b : J → ℝ) (r s : ℝ) :
    price x y r s a b =
      energy x * energy y - 2 * inner a x * inner b y +
      energy a * energy b + r * energy a + s * energy b := by
  unfold price
  congr 2
  unfold energy inner
  simp only [mul_sum,sum_mul,← sum_sub_distrib,← sum_add_distrib]
  conv_rhs => rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

private theorem unfoldFit (x a : I → ℝ) (t : ℝ) :
    fit x t a = energy a - 2*t*inner a x + t^2*energy x := by
  unfold energy inner fit
  rw [mul_sum,mul_sum,← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F2740
from: [I0412, E02848]
keywords: [least squares scale, zero factor, ridge penalty, rank one]

The scaling identity includes a zero factor with zero penalty. -/
theorem normal (y b : J → ℝ) (r : ℝ) (hr : 0 ≤ r) :
    ray y b r * (energy b + r) = inner b y := by
  unfold ray
  by_cases h : energy b + r = 0
  · have zero (j : J) : b j = 0 := by
      have e : b j ^ 2 ≤ energy b := single_le_sum
        (f := fun k => b k ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
      nlinarith
    simp [inner,zero]
  exact div_mul_cancel₀ _ h

/--
id: F2741
from: [I0412, F2739, F2740, E02848]
keywords: [scaled rounding, one factor, feasible quantization, exact improvement]

A feasible improvement on the scaled ray improves the complete
objective with the other factor held fixed. -/
theorem move (x a u : I → ℝ) (y b : J → ℝ) (r s : ℝ) (hr : 0 ≤ r)
    (win : fit x (ray y b r) u ≤ fit x (ray y b r) a) :
    price x y r s u b ≤ price x y r s a b := by
  rw [unfoldFit,unfoldFit] at win
  have e := mul_le_mul_of_nonneg_right win
    (show 0 ≤ energy b + r from add_nonneg (sum_nonneg fun _ _ => sq_nonneg _) hr)
  rw [expand,expand,← normal y b r hr]
  linarith only [e]

/--
id: F2742
from: [I0412, F2739, F2741, F2730, E02846, E02848]
keywords: [global optimum, product quantization, constrained factor, one dimensional search]

Enumerating the first rounded ray and then fitting the second factor
dominates every admissible pair. Constraints can couple all entries
of either factor internally. -/
theorem search (x : I → ℝ) (y : J → ℝ) (r s : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (P : (I → ℝ) → Prop) (Q : (J → ℝ) → Prop)
    (A : ℝ → I → ℝ) (B : ℝ → J → ℝ)
    (one : ∀ t, P (A t) ∧ ∀ a, P a → fit x t (A t) ≤ fit x t a)
    (two : ∀ t, Q (B t) ∧ ∀ b, Q b → fit y t (B t) ≤ fit y t b)
    (a : I → ℝ) (b : J → ℝ) (ha : P a) (hb : Q b) :
    ∃ t, P (A t) ∧ Q (B (ray x (A t) s)) ∧
      price x y r s (A t) (B (ray x (A t) s)) ≤ price x y r s a b := by
  let t := ray y b r
  let u := ray x (A t) s
  have p := move x a (A t) y b r s hr ((one t).2 a ha)
  have q := move y b (B u) x (A t) s r hs ((two u).2 b hb)
  refine ⟨t,(one t).1,(two u).1,le_trans ?_ p⟩
  rw [expand,expand] at q ⊢
  linarith only [q]

/--
id: F2743
from: [I0412, F2742, E02848]
keywords: [breakpoint, integer norm, monotone energy, ray enumeration]

On a positive ray a strict switch of winners requires strictly
larger squared norm. -/
theorem switch (x a b : I → ℝ) (u v : ℝ) (hu : 0 < u) (h : u < v)
    (early : fit x u a ≤ fit x u b) (late : fit x v b < fit x v a) :
    energy a < energy b := by
  rw [unfoldFit,unfoldFit] at early late
  have rise : inner a x < inner b x := by
    by_contra! no
    nlinarith [mul_nonneg (sub_nonneg.mpr h.le) (sub_nonneg.mpr no)]
  nlinarith [mul_pos hu (sub_pos.mpr rise)]

end
end Akita.ProductGrid
