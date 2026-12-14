import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! One honest attempt, conditioned on the unsigned supports. Output
coordinates may share all sign bits. The signs themselves range over
the entire Boolean cube, with fixed input digits. -/

namespace Akita.Fold
open Fintype Real

variable {I J : Type*} [Fintype I] [DecidableEq I]

def signed (w : I → ℝ) (s : I → Bool) : ℝ := ∑ i, if s i then w i else -w i

/--
id: F0045
from: [I0037, I0050]
keywords: [random signs, concentration bound, moment generating function]

Exponential sum for one response coefficient over the sign cube.
-/
theorem signed_mgf (w : I → ℝ) (t : ℝ) :
    (∑ s, exp (t * signed w s)) ≤ (card (I → Bool) : ℝ) * exp (t^2 * (∑ i, w i ^ 2) / 2) := by
  let f (i : I) (b : Bool) := exp (t * if b then w i else -w i)
  calc
    _ = ∏ i, ∑ b, f i b := by
      rw [Fintype.prod_sum (κ := fun _ => Bool) f]
      simp only [signed, Finset.mul_sum, Real.exp_sum, f]
    _ ≤ ∏ i, 2 * exp ((t * w i)^2 / 2) := by
      apply Finset.prod_le_prod
      · intro i _
        exact Finset.sum_nonneg fun _ _ => exp_nonneg _
      intro i _
      have h := cosh_le_exp_half_sq (t * w i)
      rw [cosh_eq] at h
      simp [f]
      linarith
    _ = _ := by
      rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, ← Real.exp_sum,
        card_fun, card_bool, Nat.cast_pow, Nat.cast_ofNat]
      simp only [mul_pow, div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]

/--
id: F0046
from: [I0050, F0045]
keywords: [random signs, concentration bound, coefficient tail]

A tail bound for a single coefficient given its squared weights.
-/
theorem sign_tail (w : I → ℝ) {V L : ℝ} (hv : 0 < V) (hl : 0 ≤ L)
    (energy : ∑ i, w i ^ 2 ≤ V) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, L ≤ |signed w s|) :
    (bad.card : ℝ) ≤ 2 * card (I → Bool) * exp (-(L^2) / (2*V)) := by
  let t := L / V
  have ht : 0 ≤ t := div_nonneg hl hv.le
  have bound (s) (hs : s ∈ bad) :
      exp (t * L) ≤ exp (t * signed w s) + exp (-t * signed w s) := by
    rcases le_abs.mp (large s hs) with h | h
    · exact le_add_of_le_of_nonneg (exp_le_exp.mpr (mul_le_mul_of_nonneg_left h ht)) (exp_nonneg _)
    · apply le_add_of_nonneg_of_le (exp_nonneg _)
      rw [neg_mul, ← mul_neg]
      exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left h ht)
  apply le_of_mul_le_mul_right _ (exp_pos (t * L))
  calc
    _ = ∑ _ ∈ bad, exp (t * L) := by rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ s ∈ bad, (exp (t * signed w s) + exp (-t * signed w s)) := Finset.sum_le_sum bound
    _ ≤ ∑ s, (exp (t * signed w s) + exp (-t * signed w s)) := by
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        (fun _ _ _ => add_nonneg (exp_nonneg _) (exp_nonneg _))
    _ ≤ 2 * card (I → Bool) * exp (t^2 * V / 2) := by
      rw [Finset.sum_add_distrib, mul_assoc, two_mul]
      have eq : exp (t^2 * (∑ i, w i ^ 2) / 2) ≤ exp (t^2 * V / 2) :=
        exp_le_exp.mpr (by gcongr)
      apply add_le_add
      · exact (signed_mgf w t).trans (mul_le_mul_of_nonneg_left eq (by positivity))
      · have neg := signed_mgf w (-t)
        rw [neg_sq] at neg
        exact neg.trans (mul_le_mul_of_nonneg_left eq (by positivity))
    _ = _ := by
      rw [mul_assoc _ (exp _) (exp _), ← exp_add]
      congr 2
      unfold t
      field_simp
      ring

/--
id: F0047
from: [I0044, I0050, F0046]
keywords: [random signs, concentration bound, shared signs]

Any number of responses may share the same signs. The bound counts
all tested coefficients and requires no independence of their values.
-/
theorem joint_tail [Fintype J] (w : J → I → ℝ) {V L : ℝ} (hv : 0 < V) (hl : 0 ≤ L)
    (energy : ∀ j, ∑ i, w j i ^ 2 ≤ V) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ∃ j, L ≤ |signed (w j) s|) :
    (bad.card : ℝ) ≤ card J * (2 * card (I → Bool) * exp (-(L^2) / (2*V))) := by
  classical
  let hit (j : J) := Finset.univ.filter (fun s => L ≤ |signed (w j) s|)
  have sub : bad ⊆ Finset.univ.biUnion hit := by
    intro s hs
    obtain ⟨j,hj⟩ := large s hs
    exact Finset.mem_biUnion.mpr ⟨j,Finset.mem_univ _,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hj⟩⟩
  have num := (Finset.card_le_card sub).trans Finset.card_biUnion_le
  calc
    _ ≤ ((∑ j, (hit j).card : ℕ) : ℝ) := by exact_mod_cast num
    _ = ∑ j, ((hit j).card : ℝ) := by rw [Nat.cast_sum]
    _ ≤ ∑ _ : J, 2 * card (I → Bool) * exp (-(L^2) / (2*V)) :=
      Finset.sum_le_sum fun j _ => sign_tail (w j) hv hl (energy j) (hit j)
        fun _ h => (Finset.mem_filter.mp h).2
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/--
id: F0048
from: [I0045, I0050, F0047]
keywords: [random signs, concentration bound, 342 blocks]

Example for 342 blocks and squared weights at most 71 per block,
normalized by the digit cap. This bounds honest rejections only.
-/
theorem d64_tail [Fintype J] (w : J → I → ℝ) (count : card J ≤ 2^30)
    (energy : ∀ j, ∑ i, w j i ^ 2 ≤ 342*71) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ∃ j, 1152 ≤ |signed (w j) s|) :
    (bad.card : ℝ) * 256 ≤ card (I → Bool) := by
  have h := joint_tail w (by norm_num) (by norm_num) energy bad large
  have cap : (card J : ℝ) ≤ 2^30 := by exact_mod_cast count
  have num : (2:ℝ)^39 ≤ exp (1152^2 / (2 * (342 * 71))) := by
    calc
      _ ≤ (2.71:ℝ)^27 * (1 + 0.3) := by norm_num
      _ ≤ exp 1 ^ 27 * exp 0.3 := by
        have h1 : (2.71:ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
        have h2 : (1:ℝ) + 0.3 ≤ exp 0.3 := by linarith [add_one_le_exp (0.3:ℝ)]
        gcongr
      _ ≤ _ := by rw [← exp_nat_mul, ← exp_add, exp_le_exp]; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 256)).trans ?_
  rw [neg_div, exp_neg]
  calc
    _ ≤ 2^30 * (2 * (card (I → Bool) : ℝ) * ((2:ℝ)^39)⁻¹) * 256 := by gcongr
    _ = _ := by ring

end Akita.Fold
