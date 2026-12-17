import Akita.StarOpening
import Akita.Reciprocals
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Block

/-! I0569. Compare universal and fixed-support row budgets.
The source tables must be fixed before an interactive tag test. -/
namespace Akita.SupportRank
open Finset
variable {I T S F : Type} {n : ℕ} [Field F] [Fintype S]

/--
id: F3836
from: [I0569, E04004, E04007]
keywords: [minimum rank, admissible support, triangular minor, inner dimension]

The diagonal entries must be nonzero but can otherwise be chosen
freely. The two matrices here are restricted to the witness endpoints.
-/
theorem triangle (A : Fin n → S → F) (B : S → Fin n → F)
    (diag : ∀ i, (∑ s, A i s * B s i) ≠ 0)
    (empty : ∀ i j, j < i → (∑ s, A i s * B s j) = 0) :
    n ≤ Fintype.card S := by
  let U := Matrix.of A
  let V := Matrix.of B
  have tri : (U * V).BlockTriangular id := by
    intro i j h
    exact empty i j h
  have det : (U * V).det ≠ 0 := by
    rw [Matrix.det_of_upperTriangular tri]
    exact prod_ne_zero_iff.mpr (fun i _ => diag i)
  have q := (Matrix.rank_mul_le_left U V).trans (Matrix.rank_le_card_width U)
  rw [Matrix.rank_of_isUnit _ ((Matrix.isUnit_iff_isUnit_det _).mpr
    (isUnit_iff_ne_zero.mpr det)), Fintype.card_fin] at q
  exact q

/--
id: F3837
from: [I0569, F3830, F3836, E04004]
keywords: [independent edge tags, matching, identity minor, bilinear rank]

Any inner size valid for every assignment supported on the edges
must be large enough for the assignment selecting just a matching.
-/
theorem allTags (G : I → T → Prop) (l : Fin n → I) (r : Fin n → T)
    (hl : Function.Injective l) (hr : Function.Injective r)
    (live : ∀ k, G (l k) (r k))
    (all : ∀ z : I → T → F, (∀ i t, ¬ G i t → z i t = 0) →
      ∃ A : I → S → F, ∃ B : S → T → F, ∀ i t, ∑ s, A i s * B s t = z i t) :
    n ≤ Fintype.card S := by
  classical
  let z := fun i t => if ∃ k, l k = i ∧ r k = t then (1 : F) else 0
  have support : ∀ i t, ¬ G i t → z i t = 0 := by
    intro i t h
    apply if_neg
    rintro ⟨k,rfl,rfl⟩
    exact h (live k)
  obtain ⟨A,B,eq⟩ := all z support
  refine triangle (fun i => A (l i)) (fun s j => B s (r j)) ?_ ?_
  · intro i
    rw [eq]
    simp [z, show ∃ k, l k = l i ∧ r k = r i from ⟨i,rfl,rfl⟩]
  intro i j h
  rw [eq]
  apply if_neg
  rintro ⟨k,u,v⟩
  exact (ne_of_lt h) ((hr v).symm.trans (hl u))

section
variable [Fintype I] [Fintype T]

/--
id: F3838
from: [I0569, F3831, E04004]
keywords: [rank factorization, rank-one test, endpoint tags, sparse bilinear form]

For one channel, absorb both random vectors into the fixed factors.
Sum over channels outside this identity.
-/
theorem rows (C : I → T → F) (A : I → S → F) (B : S → T → F)
    (eq : ∀ i t, C i t = ∑ s, A i s * B s t)
    (a w : I → F) (b y : T → F) :
    (∑ i, ∑ t, a i * C i t * b t * (w i * y t)) =
      ∑ s, (∑ i, a i * A i s * w i) * (∑ t, b t * B s t * y t) := by
  simp only [eq, mul_sum, sum_mul]
  conv_lhs =>
    arg 2
    ext i
    rw [sum_comm]
  rw [sum_comm]
  refine sum_congr rfl fun s _ => ?_
  rw [sum_comm (s := (univ : Finset T))]
  refine sum_congr rfl fun i _ => sum_congr rfl fun t _ => ?_
  ring

/--
id: F3839
from: [I0569, F3832, F3838]
keywords: [off-grid evaluation, transpose, factored selector, common channel]

The folded owner vector returns to the corresponding tagged endpoint
source. Use the transpose on the other side.
-/
theorem terminal (A : I → S → F) (a w : I → F) (p : S → F) :
    (∑ s, p s * (∑ i, a i * A i s * w i)) =
      ∑ i, (a i * ∑ s, p s * A i s) * w i := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun s _ => ?_
  ring

/--
id: F3840
from: [I0170, I0569, F0946, E04004]
keywords: [fixed discrepancy, support scale, independent endpoints, conditional soundness]

Every erroneous live score survives a nonzero public multiplier.
The offset may include the result of fixing an earlier embedding tag.
-/
theorem detect [DecidableEq I] [DecidableEq T] [Fintype F] [DecidableEq F]
    (C d : I → T → F) (i : I) (t : T) (c : F)
    (live : C i t ≠ 0) (bad : d i t ≠ 0)
    (accepted : Finset ((T → F) × (I → F)))
    (ok : ∀ x ∈ accepted, c + (∑ j, ∑ u, x.2 j * C j u * x.1 u * d j u) = 0) :
    Suffix.bound (Suffix.Q F) 2 accepted := by
  refine Reciprocals.rankOne c (fun j u => C j u * d j u) i t
    (mul_ne_zero live bad) accepted ?_
  intro x hx
  rw [← ok x hx]
  simp only [mul_sum]
  congr 1
  refine sum_congr rfl fun j _ => sum_congr rfl fun u _ => ?_
  ring

end

/--
id: F3841
from: [I0569, F3836, F3838, E04004]
keywords: [pivot, rank-one term, degree one, duplicate rows, no fill]

A forced singleton column can eliminate its whole row with no
remaining fill. More generally several identical rows can share it.
-/
theorem peel [DecidableEq I] (C : I → T → F) (rep : I) (group : Finset I)
    (same : ∀ i ∈ group, ∀ t, C i t = C rep t) (i : I) (t : T) :
    C i t = (if i ∈ group then (1 : F) else 0) * C rep t +
      (if i ∈ group then 0 else C i t) := by
  by_cases h : i ∈ group
  · simp [h, same i h t]
  · simp [h]

/--
id: F3842
from: [I0569, F3838, E04008]
keywords: [zero-sum column, row difference, dependent pivot, fixed support]

A zero-sum column can remove any one row by differencing all
the other source values against it. Include endpoint tags in w.
-/
theorem zeroSum [Fintype I] [DecidableEq I] (w d : I → F)
    (p : I) (h : ∑ i, d i = 0) :
    ∑ i, w i * d i = ∑ i ∈ univ.erase p, (w i - w p) * d i := by
  have drop := sum_erase_add (univ : Finset I) (fun i => (w i - w p) * d i) (mem_univ p)
  simp only [sub_self, zero_mul, add_zero] at drop
  rw [drop]
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, h, mul_zero, sub_zero]

end Akita.SupportRank
