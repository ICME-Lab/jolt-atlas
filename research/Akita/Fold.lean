import Akita.Recovery
import Mathlib.LinearAlgebra.Pi
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Pi

/-! One Akita group, at the level of the recomposed response (equation 9).
The module action may use the challenge subring. No sampler, shortness,
commitment scheme or Fiat-Shamir reduction is assumed to have been verified. -/

namespace Akita.Fold
open Function
variable {R I X Y : Type*} [Ring R] [Fintype I]
  [AddCommGroup X] [Module R X] [AddCommGroup Y] [Module R Y]

def response (c : I → R) (x : I → X) : X := ∑ i, c i • x i

/--
id: F0005
from: [I0010, I0023]
keywords: [Fold response, linear recovery, common linear check]

The same response supplies every common linear check over the challenge ring.
For example, take the product of a packing map and an inner commitment map.
-/
theorem map_response (H : X →ₗ[R] Y) (c : I → R) (x : I → X) :
    H (response c x) = response c (H ∘ x) := by
  simp [response, map_sum]

/--
id: F0006
from: [I0010]
keywords: [Fold response, linear recovery, challenge difference]

Varying one challenge isolates the corresponding source contribution.
-/
theorem response_sub (c d : I → R) (i : I) (same : ∀ j, j ≠ i → c j = d j)
    (x : I → X) : response c x - response d x = (c i - d i) • x i := by
  unfold response
  rw [← Finset.sum_sub_distrib, Fintype.sum_eq_single i, sub_smul]
  intro j hj
  rw [same j hj, sub_self]

/--
id: F0007
from: [I0010, F0006]
keywords: [Fold response, linear recovery, unit difference]

If two exact responses agree for two sources and the changed coefficient
has unit difference, those sources coincide at the varied position.
-/
theorem fork_eq {c d : I → R} {i : I} (same : ∀ j, j ≠ i → c j = d j)
    (unit : IsUnit (c i - d i)) {x y : I → X}
    (hc : response c x = response c y) (hd : response d x = response d y) :
    x i = y i := by
  apply unit.smul_left_cancel.mp
  rw [← response_sub c d i same, ← response_sub c d i same, hc, hd]

/--
id: F0008
from: [I0009, I0010, F0005, F0007]
keywords: [Fold response, linear recovery, fork extraction]

A candidate per-block relation is forced at the forked slot, provided
the two recomposed responses differ by the indicated source contribution
and the same per-block targets are bound on both branches.
-/
theorem fork_relation (H : X →ₗ[R] Y) {c d : I → R} {i : I}
    (same : ∀ j, j ≠ i → c j = d j) (unit : IsUnit (c i - d i))
    {z z' x : X} {e : I → Y} (link : z - z' = (c i - d i) • x)
    (hc : H z = response c e) (hd : H z' = response d e) :
    H x = e i := by
  apply unit.smul_left_cancel.mp
  rw [← map_smul, ← link, map_sub, hc, hd, response_sub c d i same]

/--
id: F0009
from: [I0012, I0031, F0007]
keywords: [Fold response, linear recovery, pre-challenge state]

A state formed before the draw can support every admissible response
exactly iff it retains the represented source. The input type can encode
constraints on digits, sparsity or how the source was generated.
-/
theorem before_draw_iff {T A : Type*} (keep : T → A) (source : T → I → X)
    (allowed : (I → R) → Prop)
    (forks : ∀ i, ∃ c d, allowed c ∧ allowed d ∧
      (∀ j, j ≠ i → c j = d j) ∧ IsUnit (c i - d i)) :
    (∀ c, allowed c → FactorsThrough (response c ∘ source) keep) ↔
      FactorsThrough source keep := by
  constructor
  · intro h x y he
    funext i
    obtain ⟨c, d, hc, hd, hs, hu⟩ := forks i
    exact fork_eq hs hu (h c hc he) (h d hd he)
  · intro h c _ x y he
    exact congrArg (response c) (h he)

section Count
variable {C : Type*} [Fintype C] [DecidableEq I]

/--
id: F0010
from: [I0010, F0007]
keywords: [Fold response, linear recovery, collision count]

For distinct inputs at most one in |C| challenge tuples can give equal
responses, counted over the full Cartesian support. This is a counting bound
before any response-dependent rejection.
-/
theorem collision_count (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    {x y : I → X} (ne : x ≠ y) (good : Finset (I → C))
    (eq : ∀ t ∈ good, response (a ∘ t) x = response (a ∘ t) y) :
    good.card * Fintype.card C ≤ Fintype.card (I → C) := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp ne
  let pack : (↥good × C) → I → C := fun p => update p.1.val i p.2
  have inj : Injective pack := by
    rintro ⟨⟨t, ht⟩, u⟩ ⟨⟨s, hs⟩, v⟩ h
    change update t i u = update s i v at h
    have off (j) (hj : j ≠ i) : t j = s j := by
      simpa [update_of_ne hj] using congrFun h j
    have atSlot : t i = s i := by
      by_contra hn
      exact hi (fork_eq (c := a ∘ t) (d := a ∘ s)
        (fun j hj => congrArg a (off j hj)) (units _ _ hn) (eq t ht) (eq s hs))
    have ts : t = s := funext fun j => if hj : j = i then hj ▸ atSlot else off j hj
    exact Prod.ext (Subtype.ext ts) (by simpa using congrFun h i)
  simpa only [Fintype.card_prod, Fintype.card_coe] using Fintype.card_le_of_injective pack inj

/--
id: F0011
from: [I0012, F0009, F0010]
keywords: [Fold response, linear recovery, failure probability]

Even allowing failures, two distinct inputs with the same state cannot
both succeed on more than (1 + 1/|C|)/2 of the draws with a fixed decoder.
-/
theorem frequent_recovery {T A : Type*} (keep : T → A) (source : T → I → X)
    (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    (decode : A → (I → C) → X) (ok : T → Finset (I → C))
    (correct : ∀ x, ∀ t ∈ ok x, decode (keep x) t = response (a ∘ t) (source x))
    (many : ∀ x, Fintype.card (I → C) * (Fintype.card C + 1) <
      (ok x).card * Fintype.card C * 2) : FactorsThrough source keep := by
  classical
  intro x y he
  by_contra ne
  have bound := collision_count a units ne (ok x ∩ ok y) (by
    intro t ht
    obtain ⟨hx, hy⟩ := Finset.mem_inter.mp ht
    rw [← correct x t hx, ← correct y t hy, he])
  have total := congrArg (fun n => n * Fintype.card C)
    (Finset.card_union_add_card_inter (ok x) (ok y))
  have union := Nat.mul_le_mul_right (Fintype.card C) (Finset.card_le_univ (ok x ∪ ok y))
  have mx := many x
  have my := many y
  simp only [Nat.add_mul, Nat.mul_add, Nat.mul_one] at total mx my
  omega
end Count

end Akita.Fold
