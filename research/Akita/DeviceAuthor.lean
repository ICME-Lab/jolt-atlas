import Akita.EntryPrices
import Akita.WideEnvelope

/-! I0587. Conditions for stacking whole signed tables and for exact
integer projections on independently scheduled reductions. -/
namespace Akita.DeviceAuthor
open Finset Suffix RowCheck EntryPrices

section Stacks
variable {F : Type} [Field F] {Ω B I : Type}

structure Stack (F : Type) where
  low : ℕ
  high : ℕ
  table : Row (low+high) → F
  point : V F low
  sent : Row high → F

noncomputable def actual (c : Stack F) (j : Row c.high) : F :=
  project (fun i => c.table (Fin.append i j)) c.point

noncomputable def error (c : Stack F) (j : Row c.high) : F := c.sent j - actual c j

def accepts (c : Stack F) (y : V F c.high) : Prop :=
  project c.sent y = project c.table (Fin.append c.point y)

/--
id: F3909
from: [I0587, F1484, E04157]
keywords: [Akita, stacked singleton, common point, low coordinates, vector claim]

One high-coordinate comparison checks the projection of the entire ordered
error vector. Both sides include every padded slot.
-/
theorem defect (c : Stack F) (y : V F c.high) :
    accepts c y ↔ project (error c) y = 0 := by
  unfold accepts
  rw [EntryPrices.split]
  simp only [project, error, actual, sub_mul, sum_sub_distrib, sub_eq_zero]

/--
id: F3910
from: [I0587, F3909, E04157]
keywords: [zero padding, public support, singleton opening, trace plane]

Known zero sections require no transmitted values. The comparison uses
only the live coefficients if the committed padding also vanishes.
-/
theorem padding (c : Stack F) (live : Finset (Row c.high)) (y : V F c.high)
    (sent : ∀ j ∉ live, c.sent j = 0)
    (pad : ∀ j ∉ live, ∀ i, c.table (Fin.append i j) = 0) :
    accepts c y ↔ ∑ j ∈ live, error c j * eqWeight y j = 0 := by
  rw [defect, project]
  have eq : (∑ j ∈ live, error c j * eqWeight y j) =
      ∑ j, error c j * eqWeight y j := by
    apply sum_subset (subset_univ live)
    intro j _ hj
    simp [error, actual, project, sent j hj, pad j hj]
  rw [eq]

variable [Fintype F] [DecidableEq F]

/--
id: F3911
from: [I0587, F1487, F1489, F3909, E04157]
keywords: [conditional soundness, Akita opening, marginal distribution, multilinear restriction]

Only the selected stack's high point needs a uniform marginal. The
successful set may also depend on arbitrary other coordinates of the tape.
-/
theorem marginal [Fintype Ω] [Fintype B] (c : Stack F) (j : Row c.high)
    (wrong : c.sent j ≠ actual c j) (order : Ω ≃ V F c.high × B)
    (s : Finset Ω) (ok : ∀ w ∈ s, accepts c (order w).1) :
    bound (Q F) c.high s := by
  classical
  let z := univ.filter (accepts c)
  have a : bound (Q F) c.high z := by
    refine oneBlock (error c) j (sub_ne_zero.mpr wrong) (Equiv.refl _) z ?_
    exact fun y hy => (defect c y).mp (mem_filter.mp hy).2
  have b : bound (Q F) c.high (s.map order.toEmbedding) := by
    apply first _ z a
    intro u hu
    obtain ⟨w, hw, rfl⟩ := mem_map.mp hu
    exact mem_filter.mpr ⟨mem_univ _,ok w hw⟩
  unfold bound at b ⊢
  rw [card_map, ← Fintype.card_congr order] at b
  exact b

/--
id: F3912
from: [I0587, F0614, F3911, E04157]
keywords: [parallel opening, shared challenge, interactive soundness, simultaneous acceptance]

Fix every vector before sampling and require every comparison. Even
overlapping blocks of coins incur at most the largest high arity divided
by the field order. In the 8, 9 and 10 bit layout take width = 10.
-/
theorem simultaneous [Fintype Ω] (c : I → Stack F) (extra : I → ℕ)
    (order : ∀ i, Ω ≃ V F (c i).high × V F (extra i))
    (width : ℕ) (cap : ∀ i, (c i).high ≤ width)
    (wrong : ∃ i j, (c i).sent j ≠ actual (c i) j)
    (s : Finset Ω) (ok : ∀ w ∈ s, ∀ i, accepts (c i) (order i w).1) :
    bound (Q F) width s := by
  obtain ⟨i,j,h⟩ := wrong
  exact Entry.weaker (marginal (c i) j h (order i) s fun w hw => ok w hw i) (cap i)

/--
id: F3913
from: [I0587, F1487, F3909, E04157]
keywords: [independent openings, simultaneous faults, product bound, conditional soundness]

Two fixed incorrect vectors give a multiplicative bound when the two high
points are independent. The single-error guarantee needs no such premise.
-/
theorem independent (c d : Stack F) (i : Row c.high) (j : Row d.high)
    (bad : c.sent i ≠ actual c i) (other : d.sent j ≠ actual d j)
    (s : Finset (V F c.high × V F d.high))
    (ok : ∀ w ∈ s, accepts c w.1 ∧ accepts d w.2) :
    bound (Q F * Q F) (c.high*d.high) s := by
  classical
  let z (v : Stack F) := univ.filter (accepts v)
  have small (v : Stack F) (k : Row v.high) (h : v.sent k ≠ actual v k) :
      bound (Q F) v.high (z v) := by
    apply oneBlock (error v) k (sub_ne_zero.mpr h) (Equiv.refl _)
    exact fun y hy => (defect v y).mp (mem_filter.mp hy).2
  have sub : s ⊆ (z c) ×ˢ (z d) := fun w hw => mem_product.mpr
    ⟨mem_filter.mpr ⟨mem_univ _, (ok w hw).1⟩,mem_filter.mpr ⟨mem_univ _, (ok w hw).2⟩⟩
  unfold bound
  refine (Nat.mul_le_mul_right _ (card_le_card sub)).trans ?_
  rw [card_product,Fintype.card_prod, mul_mul_mul_comm, mul_mul_mul_comm c.high d.high]
  exact Nat.mul_le_mul (small c i bad) (small d j other)
end Stacks

section Products
variable {C : Type*} [Fintype C]

/--
id: F3914
from: [I0587, E04158]
keywords: [binary64, arbitrary reduction order, signed cancellation, sharp bound, partial sums]

The exact test for all subset sums to fit uses both the absolute total
and the sum of magnitudes. It can save up to a factor of two.
-/
theorem sharp (v : C → ℤ) (R : ℤ) :
    (∀ s : Finset C, |∑ i ∈ s, v i| ≤ R) ↔
      (∑ i, |v i|) + |∑ i, v i| ≤ 2 * R := by
  let p := univ.filter (fun i => 0 ≤ v i)
  let n := univ.filter (fun i => v i < 0)
  have plus : 2 * (∑ i ∈ p, v i) = (∑ i, |v i|) + ∑ i, v i := by
    unfold p
    rw [sum_filter,mul_sum,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    split
    · rw [abs_of_nonneg (by assumption)]
      ring
    · rw [abs_of_neg (by omega)]
      ring
  have minus : 2 * (∑ i ∈ n, v i) = (∑ i, v i) - ∑ i, |v i| := by
    unfold n
    rw [sum_filter,mul_sum,← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    split
    · rw [abs_of_neg (by assumption)]
      ring
    · rw [abs_of_nonneg (by omega)]
      ring
  rw [← le_sub_iff_add_le', abs_le]
  constructor
  · intro h
    have x := abs_le.mp (h p)
    have y := abs_le.mp (h n)
    omega
  intro h s
  have a : ∑ i ∈ s, v i ≤ ∑ i ∈ p, v i := by
    unfold p
    rw [sum_filter]
    refine le_trans (b := ∑ i ∈ s, if 0 ≤ v i then v i else 0) ?_ ?_
    · exact sum_le_sum fun i _ => by split <;> omega
    exact sum_le_sum_of_subset_of_nonneg (subset_univ s) fun i _ _ => by split <;> omega
  have b : ∑ i ∈ n, v i ≤ ∑ i ∈ s, v i := by
    unfold n
    rw [sum_filter]
    refine le_trans (b := ∑ i ∈ s, if v i < 0 then v i else 0) ?_ ?_
    · rw [← neg_le_neg_iff,← sum_neg_distrib,← sum_neg_distrib]
      exact sum_le_sum_of_subset_of_nonneg (subset_univ s) fun i _ _ => by split <;> omega
    exact sum_le_sum fun i _ => by split <;> omega
  rw [abs_le]
  omega

variable [DecidableEq C]

inductive Tree (v : C → ℤ) (round : ℤ → ℤ) : Finset C → ℤ → Prop
  | leaf (i : C) : Tree v round {i} (round (v i))
  | add {s t a b} (dj : Disjoint s t) (l : Tree v round s a) (r : Tree v round t b) :
      Tree v round (s ∪ t) (round (a+b))

/--
id: F3915
from: [I0587, F3914, E04158]
keywords: [binary64, exact integer matrix product, rounding, disjoint reduction tree]

Assume each rounded operation preserves integers in the exact range.
Then every disjoint binary reduction of the products is exact, including
the leaves. This is an arithmetic contract, independent of CUDA semantics.
-/
theorem tree {v : C → ℤ} {round : ℤ → ℤ} {s : Finset C} {z : ℤ}
    (stable : ∀ x, |x| ≤ 2^53 → round x = x)
    (certificate : (∑ i, |v i|) + |∑ i, v i| ≤ 2 * 2^53)
    (r : Tree v round s z) :
    z = ∑ i ∈ s, v i := by
  have ranges := (sharp v (2^53)).mpr certificate
  induction r with
  | leaf i => simpa only [sum_singleton] using stable _ (ranges {i})
  | @add a b x y dj _ _ l r =>
    rw [l,r,← sum_union dj]
    exact stable _ (ranges _)

omit [DecidableEq C] in
/--
id: F3916
from: [I0587, F2995, E04156, E04158]
keywords: [attention, common mass, diagonal correction, binary64, direct output projection]

A public bound on the registered output rows and peak value coordinates
controls every partial sum, even when each coordinate uses a different
mass distribution. The added diagonal mass must be included.
-/
theorem attention {J : Type*} [Fintype J] (w m : C → ℤ) (p v : C → J → ℤ)
    (pos : ∀ i j, 0 ≤ p i j) (mass : ∀ i, ∑ j, p i j = 4096)
    (peak : ∀ i j, |v i j| ≤ m i)
    (budget : 4096*(∑ i, |w i| * m i) ≤ 2^53) (s : Finset C) :
    |∑ i ∈ s, w i * (∑ j, p i j * v i j)| ≤ 2^53 := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  refine (sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun _ _ _ => abs_nonneg _)).trans ?_
  refine le_trans ?_ budget
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  rw [abs_mul,mul_left_comm (4096:ℤ)]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [← mass i,sum_mul]
  apply sum_le_sum
  intro j _
  rw [abs_mul,abs_of_nonneg (pos i j)]
  exact mul_le_mul_of_nonneg_left (peak i j) (pos i j)

omit [DecidableEq C] in
open WideEnvelope in
/--
id: F3917
from: [I0587, F2993, F2994, E04156, E04158]
keywords: [FFN, split projection, exact binary64, arithmetic right shift, signed dot product]

One public absolute envelope and one row norm bound guarantee exact
integer ranges on both sides of the 22-bit split for every reduction
order. Neither limb needs a separate activation bound for its partial sums.
-/
theorem limbs (s : Finset C) (w x : C → ℤ)
    (norm : ∑ i, |w i| ≤ 2^25) (env : ∑ i, |w i| * |x i| ≤ cap) :
    |∑ i ∈ s, w i*(x i/radix)| < 2^41 ∧ |∑ i ∈ s, w i*(x i%radix)| ≤ 2^47 ∧
    (∑ i ∈ s, w i*x i) = radix*(∑ i ∈ s, w i*(x i/radix)) + ∑ i ∈ s, w i*(x i%radix) := by
  have a := partials s w x norm env
  dsimp only at a
  refine ⟨?_,a.1,exactSplit s w x⟩
  have b := a.2.1
  rw [abs_mul,abs_of_pos (show 0 < radix by decide)] at b
  unfold radix at *
  omega
end Products

end Akita.DeviceAuthor
