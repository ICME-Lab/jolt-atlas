import Akita.RationalAlternative

/-! I0682. Gordan's strict alternative with rational coefficients,
derived from the earlier closed-system certificate. -/
namespace Akita.StrictAlternative
open Finset RationalAlternative
variable {I V : Type} [Fintype I] [Fintype V]

def clear (A : I → V → ℚ) (b : I → ℚ) :=
  ∀ w : I → ℚ, (∀ i, 0 ≤ w i) →
    (∀ v, ∑ i, w i*A i v = 0) → (∑ i, w i*b i) ≤ 0 → ∀ i, w i = 0

def liftRow (A : I → V → ℚ) (b : I → ℚ) : Option I → Option V → ℚ
  | none, none => -1
  | none, some _ => 0
  | some i, none => -b i
  | some i, some v => A i v

/--
id: F4728
from: [I0330, I0331, I0682, F2328, F2330, F2331, E04812]
keywords: [strict Farkas, rational cancellation, signed inequality, separating assignment]

If all inequalities hold strictly, no nonzero combination of
nonnegative weights can cancel the variables at nonpositive cost.
-/
theorem necessary (A : I → V → ℚ) (b : I → ℚ) (z : V → ℚ)
    (ok : ∀ i, ∑ v, z v*A i v < b i) : clear A b := by
  intro w nonneg cancel cost i
  by_contra ne
  have lt : ∑ j, w j*(∑ v, z v*A j v) < ∑ j, w j*b j := by
    refine sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (ok j).le (nonneg j)) ?_
    exact ⟨i,mem_univ _,mul_lt_mul_of_pos_left (ok i) ((nonneg i).lt_of_ne (Ne.symm ne))⟩
  simp only [mul_sum] at lt
  rw [sum_comm] at lt
  simp_rw [mul_left_comm (w _) (z _),← mul_sum,cancel,mul_zero,sum_const_zero] at lt
  exact cost.not_gt lt

/--
id: F4729
from: [I0330, I0682, F2330, E04812]
keywords: [homogeneous scale, strict feasibility, rational alternative, unit margin]

One positive scale handles all strict signs. A cancelling family
for the lifted system has zero weight on every original row,
then also on the additional row for the scale.
-/
theorem lifted (A : I → V → ℚ) (b : I → ℚ) (h : clear A b) :
    clean univ (liftRow A b) (fun _ => -1) := by
  intro w hw cancel
  have p := cancel none (mem_univ _)
  simp only [Fintype.sum_option,liftRow,mul_neg,mul_one,sum_neg_distrib] at p
  have z : ∀ i, w (some i) = 0 := by
    apply h (fun i => w (some i)) (fun _ => hw _)
    · intro v
      simpa [Fintype.sum_option,liftRow] using cancel (some v) (mem_univ _)
    · linarith only [p,hw none]
  simp [z] at p
  simp [Fintype.sum_option,z,p]

/--
id: F4730
from: [I0330, I0682, F2330, F4728, F4729, E04812]
keywords: [Gordan theorem, strict separation, rational feasible point, finite system]

The strict rational system has a solution exactly in the absence
of a nonzero cancelling family of nonpositive cost.
-/
theorem strict (A : I → V → ℚ) (b : I → ℚ) :
    (∃ z : V → ℚ, ∀ i, ∑ v, z v*A i v < b i) ↔ clear A b := by
  constructor
  · rintro ⟨z,ok⟩
    exact necessary A b z ok
  · intro h
    obtain ⟨z,ok⟩ := (alternative _ _ _).mpr (lifted A b h)
    have p := ok none
    simp [Fintype.sum_option,liftRow] at p
    have pos : 0 < z none := by linarith
    refine ⟨fun v => z (some v)/z none,fun i => ?_⟩
    have hi := ok (some i)
    simp only [Fintype.sum_option,liftRow,mul_neg] at hi
    simp_rw [div_mul_eq_mul_div,← sum_div]
    rw [div_lt_iff₀ pos]
    linarith only [hi]

end Akita.StrictAlternative
