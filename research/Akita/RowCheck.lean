import Mathlib.Algebra.MvPolynomial.SchwartzZippel
import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Data.Fintype.Pi

/-! A row-dependent range residual and an independent read error.
The multiplier occupies coordinate zero and the row point the remaining
coordinates. The errors are fixed before either is chosen. -/

namespace Akita.RowCheck
open MvPolynomial Fintype Finset

abbrev Row (n : ℕ) := Fin n → Bool
variable {n : ℕ} {F : Type*} [Field F]

def eqWeight (r : Fin n → F) (i : Row n) := ∏ k, if i k then r k else 1 - r k

noncomputable def mixed (d : F) (e : Row n → F) : MvPolynomial (Fin (n+1)) F :=
  C d + X 0 * ∑ i, C (e i) * ∏ k : Fin n, if i k then X k.succ else 1 - X k.succ

/--
id: F0114
from: [I0069, I0070, F0113]
keywords: [row check, mixed polynomial, cancellation counterexample]

A constant range violation can cancel a false read for every row point
if the additional scalar is omitted.
-/
theorem cancellation (a : F) (r : Fin n → F) :
    -a + (∑ i : Row n, a * eqWeight r i) = 0 := by
  let f (k : Fin n) (b : Bool) := if b then r k else 1 - r k
  have h : ∑ i : Row n, eqWeight r i = 1 := by
    change (∑ i : Row n, ∏ k, f k (i k)) = 1
    rw [← Fintype.prod_sum (κ := fun _ => Bool) f]
    simp [f]
  rw [← mul_sum, h, mul_one, neg_add_cancel]

/--
id: F0115
from: [I0070, F0112]
keywords: [row check, mixed polynomial, scalar identity]

The mixed polynomial evaluates to the actual scalar identity.
-/
theorem evaluate (d : F) (e : Row n → F) (r : Fin (n+1) → F) :
    eval r (mixed d e) = d + r 0 * ∑ i, e i * eqWeight (fun k => r k.succ) i := by
  simp [mixed, eqWeight, map_prod, apply_ite (eval r)]

/--
id: F0171
from: [I0070, I0081, F0115]
keywords: [row check, mixed polynomial, Boolean evaluation]

At a Boolean evaluation point exactly the indicated row remains.
-/
theorem corner (i j : Row n) :
    eqWeight (F := F) (fun k => if j k then 1 else 0) i = if i = j then 1 else 0 := by
  by_cases h : i = j
  · subst i
    rw [if_pos rfl]
    exact prod_eq_one fun k _ => by cases h : j k <;> simp [h]
  · rw [if_neg h]
    obtain ⟨k,hk⟩ := Function.ne_iff.mp h
    apply prod_eq_zero (mem_univ k)
    cases hi : i k <;> cases hj : j k <;> simp [hi,hj] at hk ⊢

/--
id: F0116
from: [I0070, F0114, F0115]
keywords: [row check, mixed polynomial, nonzero polynomial]

Any wrong row or wrong scalar gives a nonzero polynomial.
-/
theorem nonzero (d : F) (e : Row n → F) (bad : d ≠ 0 ∨ ∃ i, e i ≠ 0) :
    mixed d e ≠ 0 := by
  intro z
  have hd : d = 0 := by
    have h := evaluate d e 0
    simpa [z] using h.symm
  rcases bad with ne|⟨j,hj⟩
  · exact ne hd
  · let r : Fin (n+1) → F := Fin.cases 1 fun k => if j k then 1 else 0
    have h := evaluate d e r
    rw [z, map_zero] at h
    simp only [hd, zero_add, r, Fin.cases_zero, Fin.cases_succ, one_mul,
      corner] at h
    exact hj (by simpa using h.symm)

/--
id: F0117
from: [I0070, F0115]
keywords: [row check, mixed polynomial, equality selector]

A dimension-n equality selector and one fresh scalar cost degree n+1.
-/
theorem degree (d : F) (e : Row n → F) : (mixed d e).totalDegree ≤ n+1 := by
  unfold mixed
  refine (totalDegree_add _ _).trans (max_le (by simp) ?_)
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X, add_comm]
  apply Nat.add_le_add_right
  refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  refine (totalDegree_finset_prod _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin n, 1 := by
      apply sum_le_sum
      intro k _
      split
      · simp
      · exact (totalDegree_sub _ _).trans (by simp)
    _ = n := by simp

/--
id: F0118
from: [I0070, F0116, F0117]
keywords: [row check, mixed polynomial, soundness error]

An exact bound on the fraction of mixed scalar tests that miss a fixed error.
-/
theorem risk [DecidableEq F] (d : F) (e : Row n → F)
    (bad : d ≠ 0 ∨ ∃ i, e i ≠ 0) (S : Finset F) :
    #{r ∈ piFinset (fun _ : Fin (n+1) => S) |
       d + r 0 * (∑ i, e i * eqWeight (fun k => r k.succ) i) = 0} /
      (#S ^ (n+1) : ℚ≥0) ≤ ((n+1:ℕ) : ℚ≥0) / #S := by
  have h := schwartz_zippel_totalDegree (nonzero d e bad) S
  simp only [evaluate] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (degree d e)) (by positivity))

end Akita.RowCheck
