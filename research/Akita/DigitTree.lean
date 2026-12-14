import Mathlib.Algebra.CharP.Basic
import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.Ring

/-! One balanced coefficient instead of a selector. The two digits j
and -j-1 share the root j(j+1). The constant term checks the range,
and the first-order term reads the requested function. -/

namespace Akita.DigitTree
open Finset Polynomial

variable {F : Type*} [Field F] {n p : ℕ}
abbrev Table (n : ℕ) (F : Type*) := Fin n → Bool → F

def value (i : Fin n) (b : Bool) : F := if b then i.val else -(i.val:F)-1

def key (i : Fin n) (b : Bool) : Fin (2*n) :=
  if b then ⟨n+i.val, by omega⟩ else ⟨n-1-i.val, by omega⟩

/--
id: F0101
from: [I0065, I0068, F0081]
keywords: [digit tree, lookup, unsigned digit]

The unsigned digit for a public alphabet of size 2n, including partial high digits.
-/
theorem digits (n : ℕ) : Function.Bijective
    (fun z : Fin n × Bool => key z.1 z.2) := by
  constructor
  · rintro ⟨j,s⟩ ⟨k,t⟩ h
    have e := congrArg Fin.val h
    cases s <;> cases t <;> simp only [key, Bool.false_eq_true, ↓reduceIte] at e <;>
      first | omega | exact Prod.ext (Fin.ext (by dsimp; omega)) rfl
  · intro d
    by_cases h : d.val < n
    · exact ⟨(⟨n-1-d.val, by omega⟩, false), Fin.ext (by simp [key]; omega)⟩
    · exact ⟨(⟨d.val-n, by omega⟩, true), Fin.ext (by simp [key]; omega)⟩

/--
id: F0102
from: [I0068, F0082, F0101]
keywords: [digit tree, lookup, affine reconstruction]

Numeric reconstruction stays affine for all public widths.
-/
theorem offset (j : Fin n) (s : Bool) : value j s + (n:F) = ((key j s).val : F) := by
  cases s
  · simp only [value, key, Bool.false_eq_true, ↓reduceIte]
    rw [Nat.cast_sub (show j.val ≤ n - 1 by omega), Nat.cast_sub (show 1 ≤ n by have := j.isLt; omega),
      Nat.cast_one]
    ring
  · simp [key, value, add_comm]

def image (x : F) := x * (x+1)
def node (j : Fin n) : F := image (j.val : F)
def delta (j : Fin n) : F := ∏ i ∈ univ.erase j, (node j - node i : F)

def legal (n : ℕ) (x : F) := ∃ (j : Fin n) (s : Bool), x = value j s

private theorem at_node (i : Fin n) (b : Bool) : image (value i b : F) = node i := by
  cases b <;> simp [node, image, value]
  ring

private theorem pair (i : Fin n) (x : F) : image x = node i ↔ ∃ b, x = value i b := by
  rw [← sub_eq_zero, show image x - node i = (x - i.val) * (x - (-(i.val:F) - 1)) by
    unfold image node
    unfold image
    ring, mul_eq_zero, sub_eq_zero, sub_eq_zero]
  constructor
  · rintro (h|h)
    · exact ⟨true,h⟩
    · exact ⟨false,h⟩
  · rintro ⟨b,h⟩
    cases b
    · exact .inr h
    · exact .inl h

def slope (w x : F) (f : Table n F) (j : Fin n) : F :=
  ((x + j.val + 1) * f j true + (j.val - x) * f j false) /
  (w * (2 * (j.val:F) + 1) * delta j)

noncomputable def factor (w x : F) (f : Table n F) (j : Fin n) : F[X] :=
  C (image x - node j) + X * C (slope w x f j)

noncomputable def query (w x : F) (f : Table n F) : F[X] :=
  C w * ∏ j, factor w x f j

/--
id: F0103
from: [I0020, I0068]
keywords: [digit tree, lookup, range membership]

No lookup assumption is needed for the constant term, even on invalid input.
-/
theorem membership (w x : F) (hw : w ≠ 0) (f : Table n F) :
    (query w x f).coeff 0 = 0 ↔ legal n x := by
  simp only [coeff_zero_eq_eval_zero, query, eval_mul, eval_C, eval_prod,
    factor, eval_add, eval_X, zero_mul, add_zero, mul_eq_zero, hw, false_or,
    prod_eq_zero_iff, mem_univ, true_and, sub_eq_zero, pair, legal]

/--
id: F0104
from: [I0068, F0103]
keywords: [digit tree, lookup, perturbation degree]

The random perturbation has degree at most n, not the size of the full alphabet.
-/
theorem degree (w x : F) (f : Table n F) : (query w x f).natDegree ≤ n := by
  unfold query
  refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
  calc
    _ ≤ ∑ _ : Fin n, 1 := by
      apply sum_le_sum
      intro i _
      unfold factor
      exact (natDegree_add_le _ _).trans
        (max_le (by simp) (natDegree_mul_le.trans (by simp)))
    _ = n := by simp

variable [CharP F p]

private theorem nonzero (hp : 2*n ≤ p) (i j : Fin n) : (i.val:F) + j.val + 1 ≠ 0 := by
  have h : (i.val + j.val + 1 : ℕ) < p := by omega
  intro e
  have g := CharP.natCast_injOn_Iio F p h (show 0 < p by omega)
    (by simpa using e)
  omega

/--
id: F0105
from: [I0068, F0103]
keywords: [digit tree, lookup, Lagrange interpolation]

Distinct pairs have distinct images, so the Lagrange denominator is invertible.
-/
theorem distinct (hp : 2*n ≤ p) (j : Fin n) : (delta j : F) ≠ 0 := by
  unfold delta
  apply prod_ne_zero_iff.mpr
  intro i hi
  have ne : (j.val:F) - i.val ≠ 0 := by
    intro e
    exact (mem_erase.mp hi).1 (Fin.ext (CharP.natCast_injOn_Iio F p
      (show i.val < p by omega) (show j.val < p by omega) (sub_eq_zero.mp e).symm))
  rw [show (node j - node i : F) = (j.val - i.val : F) * ((j.val:F) + i.val + 1) by
    unfold node image
    ring]
  exact mul_ne_zero ne (nonzero hp j i)

/--
id: F0106
from: [I0068, F0083, F0105]
keywords: [digit tree, lookup, linear coefficient, LUT]

The linear coefficient yields an arbitrary table value, also for the
negative representative. It carries no spurious factor of the row weight.
-/
theorem lookup (hp : 2*n ≤ p) (w : F) (hw : w ≠ 0) (f : Table n F)
    (j : Fin n) (s : Bool) : (query w (value j s) f).coeff 1 = f j s := by
  let g := factor w (value j s) f
  have z : (g j).eval 0 = 0 := by simp [g, factor, at_node]
  have v : (derivative (g j)).eval 0 = slope w (value j s) f j := by simp [g, factor]
  have rest : (∏ i ∈ univ.erase j, g i).eval 0 = delta j := by
    simp [g, factor, at_node, delta, eval_prod]
  have h : ∀ P : F[X], P.coeff 1 = (derivative P).eval 0 := by
    intro P
    rw [← coeff_zero_eq_eval_zero, coeff_derivative]
    simp
  rw [h, query, ← mul_prod_erase univ g (mem_univ j)]
  rw [derivative_mul, derivative_C, zero_mul, zero_add, derivative_mul,
    eval_mul, eval_C, eval_add, eval_mul, eval_mul, z, zero_mul, add_zero, rest, v]
  have d : (delta j : F) ≠ 0 := distinct hp j
  have k : 2 * (j.val:F) + 1 ≠ 0 := by rw [two_mul]; exact nonzero hp j j
  unfold slope
  rw [div_mul_eq_mul_div, ← mul_div_assoc]
  apply (div_eq_iff (mul_ne_zero (mul_ne_zero hw k) d)).mpr
  cases s <;> simp only [value, Bool.false_eq_true, ↓reduceIte] <;> ring

variable {I : Type*} [Fintype I]

noncomputable def mix (P : I → F[X]) (a : I → F) : F[X] :=
  ∑ i, (P i + X * C (a i))

/--
id: F0107
from: [I0068, F0102, F0104, F0106]
keywords: [digit tree, lookup, numeric read]

Ordinary numeric reads can bypass the perturbed leaves and join in the final sum.
-/
theorem combine (P : I → F[X]) (a : I → F) (d : ℕ) (hd : 1 ≤ d)
    (cap : ∀ i, (P i).natDegree ≤ d) :
    (mix P a).natDegree ≤ d ∧ (mix P a).coeff 0 = ∑ i, (P i).coeff 0 ∧
      (mix P a).coeff 1 = ∑ i, ((P i).coeff 1 + a i) := by
  refine ⟨?_, ?_, ?_⟩
  · apply natDegree_sum_le_of_forall_le
    intro i _
    exact (natDegree_add_le _ _).trans
      (max_le (cap i) (natDegree_mul_le.trans (by simpa using hd)))
  · simp [mix, finset_sum_coeff]
  · simp [mix, finset_sum_coeff]

/--
id: F0108
from: [I0068, F0099, F0107]
keywords: [digit tree, lookup, soundness error]

A wrong range aggregate or lookup coefficient can match at most d
distinct choices after the higher coefficients have been fixed.
-/
theorem forged (P Q : F[X]) (d : ℕ) (hp : P.natDegree ≤ d) (hq : Q.natDegree ≤ d)
    (bad : P.coeff 0 ≠ Q.coeff 0 ∨ P.coeff 1 ≠ Q.coeff 1)
    (s : Finset F) (ok : ∀ t ∈ s, P.eval t = Q.eval t) : s.card ≤ d := by
  by_contra! high
  have e := eq_of_natDegree_lt_card_of_eval_eq' P Q s ok (lt_of_le_of_lt (max_le hp hq) high)
  subst Q
  simp at bad

end Akita.DigitTree
