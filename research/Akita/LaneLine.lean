import Akita.Signed
import Mathlib.Algebra.Polynomial.Roots

/-! Reduce the terminal lane and row-sum claims to a single evaluation
of the same table. The row point has already been fixed. -/

namespace Akita.LaneLine
open Finset Polynomial
abbrev Axis := Fin 3
abbrev Corner := Axis → Bool
variable {F : Type*} [Field F]

def atLane (y : Corner → F) (a : Axis → F) : F :=
  ∑ j, y j * ∏ i, if j i then a i else 1 - a i

noncomputable def line (a : Axis → F) (i : Axis) : F[X] :=
  C (a i) + X * C (1/2 - a i)

noncomputable def restriction (y : Corner → F) (a : Axis → F) : F[X] :=
  ∑ j, C (y j) * ∏ i, if j i then line a i else 1 - line a i

/--
id: F0096
from: [I0067, F0083]
keywords: [lane sum, line restriction, multilinear opening]

Evaluating the cubic on the line only asks for one multilinear opening.
-/
theorem evaluate (y : Corner → F) (a : Axis → F) (t : F) :
    (restriction y a).eval t = atLane y (fun i => a i + t * (1/2 - a i)) := by
  unfold restriction atLane
  rw [eval_finset_sum]
  apply sum_congr rfl
  intro j _
  rw [eval_mul, eval_C, eval_prod]
  congr 1
  apply prod_congr rfl
  intro i _
  cases j i <;> simp [line]

/--
id: F0097
from: [I0067, F0085, F0096]
keywords: [lane sum, line restriction, row sum]

The second endpoint of the line represents one eighth of the row sum.
-/
theorem endpoints (two : (2:F) ≠ 0) (y : Corner → F) (a : Axis → F) :
    (restriction y a).eval 0 = atLane y a ∧ 8 * (restriction y a).eval 1 = ∑ j, y j := by
  constructor
  · simp [evaluate]
  · rw [evaluate, atLane, mul_sum]
    apply sum_congr rfl
    intro j _
    have h (i : Axis) :
        (if j i then a i + 1 * (1/2 - a i) else 1 - (a i + 1 * (1/2 - a i))) = 1/2 := by
      split <;> field_simp <;> ring
    simp only [h, prod_const, card_univ, Axis, Fintype.card_fin]
    field_simp
    ring

/--
id: F0098
from: [I0067, F0096]
keywords: [lane sum, line restriction, cubic degree]

All three lane coordinates move. Degree three is sufficient for the tie.
-/
theorem degree (y : Corner → F) (a : Axis → F) : (restriction y a).natDegree ≤ 3 := by
  unfold restriction
  apply natDegree_sum_le_of_forall_le
  intro j _
  refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
  calc
    _ ≤ ∑ _ : Axis, 1 := by
      refine sum_le_sum fun i _ => ?_
      have le : (line a i).natDegree ≤ 1 := by
        unfold line
        exact (natDegree_add_le _ _).trans
          (max_le (by simp) ((natDegree_mul_le).trans (by simp)))
      split
      · exact le
      · exact (natDegree_sub_le _ _).trans (max_le (by simp) le)
    _ = 3 := by simp [Axis]

/--
id: F0099
from: [I0067, F0097, F0098]
keywords: [lane sum, line restriction, soundness error]

If either endpoint is wrong, at most three fresh line choices can pass
an exact opening. The claimed polynomial must be fixed before the choice.
-/
theorem false_end (two : (2:F) ≠ 0) (y : Corner → F) (a : Axis → F)
    (p : F[X]) (deg : p.natDegree ≤ 3)
    (falseClaim : p.eval 0 ≠ atLane y a ∨ 8 * p.eval 1 ≠ ∑ j, y j)
    (s : Finset F)
    (pass : ∀ t ∈ s, p.eval t = atLane y (fun i => a i + t * (1/2 - a i))) :
    s.card ≤ 3 := by
  by_contra! h
  have e : p = restriction y a := by
    apply eq_of_natDegree_lt_card_of_eval_eq' p _ s
    · intro t ht
      rw [evaluate, pass t ht]
    · exact lt_of_le_of_lt (max_le deg (degree y a)) h
  subst p
  exact falseClaim.elim (fun n => n (endpoints two y a).1) (fun n => n (endpoints two y a).2)

/--
id: F0100
from: [I0067, F0085]
keywords: [lane sum, line restriction, missing tie counterexample]

Omitting the tie admits four half entries with a false claimed row sum.
-/
theorem forged (two : (2:F) ≠ 0) (three : (3:F) ≠ 0) :
    ∃ (y : Signed.Lane → F) (t : F), (∀ i, y i^2 = t*y i) ∧
      (∑ i, y i^2) = 1 ∧ t ≠ ∑ i, y i := by
  refine ⟨fun i => if i.val < 4 then 1/2 else 0, 1/2, ?_, ?_, ?_⟩
  · intro i
    by_cases h : i.val < 4 <;> simp [h,sq]
  · have four : (4:F) ≠ 0 := by rw [show (4:F) = 2^2 by norm_num]; exact pow_ne_zero _ two
    norm_num [Signed.Lane, Fin.sum_univ_succ]
    field_simp
    ring
  · intro eq
    norm_num [Signed.Lane, Fin.sum_univ_succ] at eq
    field_simp at eq
    apply three
    linear_combination eq

end Akita.LaneLine
