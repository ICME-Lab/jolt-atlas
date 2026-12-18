import Akita.ChunkedResidues
import Akita.GuardedHistogram

/-! I0745. Clear each slab's own denominator before projecting the errors.
Condition on genuine roots and a histogram fixed before the guarded query. -/
namespace Akita.RootResiduals
open Finset RowCheck LateResidues Suffix
variable {I J F : Type*} [Field F] {k : ℕ}

/--
id: F5556
from: [I0745, F1060, F4411]
keywords: [high index, reciprocal, dot product, shared point, no inversion]

A high-coordinate sumcheck terminal needs one mixed table read.
There is no assumption on D at the non-Boolean endpoint.
-/
theorem endpoint (s : Finset I) (c f q : I → F) (v e n d : F) :
    v = (∑ i ∈ s, c i * f i) + e * (n - d * ∑ i ∈ s, c i * q i) ↔
    v - e * n = ∑ i ∈ s, c i * (f i - e * d * q i) := by
  have h : (∑ i ∈ s, c i * (f i - e*d*q i)) =
      (∑ i ∈ s, c i * f i) - e*d*(∑ i ∈ s, c i * q i) := by
    rw [mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [h]
  constructor <;> intro a <;> linear_combination a

/--
id: F5557
from: [I0745, F1059, F5556]
keywords: [slab projection, signed limbs, single table, common dictionary]

Interpolating either public read along the slab axis is equivalent
to first interpolating every histogram cell at that point.
-/
theorem commute (s : Finset I) (a : Finset J) (c : I → J → F)
    (t : I → F) (x : J → F) :
    (∑ i ∈ s, t i * ∑ j ∈ a, c i j * x j) =
      ∑ j ∈ a, (∑ i ∈ s, t i * c i j) * x j := by
  simp only [mul_sum,sum_mul,mul_assoc]
  rw [sum_comm]

variable [Fintype F] [DecidableEq F]

/--
id: F5558
from: [I0745, F0956, F1810]
keywords: [cleared numerator, repeated root, false histogram, pole collision]

It suffices that a zero residual in one fixed false slab implies
the rational identity off that slab's poles. Charge even every pole.
-/
theorem one (s : Finset I) (u w : I → F) (d : Finset F) (c : F → F)
    (bad : ∃ x ∈ poles s u d, bins s u w x - pad d c x ≠ 0)
    (a : Finset F) (pass : ∀ z ∈ a, z ∉ poles s u d →
      (∑ i ∈ s, w i/(z-u i)) = ∑ j ∈ d, c j/(z-j)) :
    bound (Q F) (2*(s.card+d.card)-1) a := by
  let p := poles s u d
  have cap := (ColumnLookup.late s u w d c bad (a \ p)
    (fun _ h => (mem_sdiff.mp h).2)
    (fun _ h => pass _ (mem_sdiff.mp h).1 (mem_sdiff.mp h).2)).2
  have size : p.card ≤ s.card + d.card := cardinality s u d
  have le : a.card ≤ (a \ p).card + p.card :=
    (card_le_card (show a ⊆ (a \ p) ∪ p by
      intro z hz
      by_cases h : z ∈ p
      · exact mem_union_right _ h
      exact mem_union_left _ (mem_sdiff.mpr ⟨hz,h⟩))).trans (card_union_le _ _)
  rw [bound, Q]
  exact Nat.mul_le_mul_right _ (by omega)

/--
id: F5559
from: [I0745, F0534, F1064, F5558]
keywords: [root projection, label total, arbitrary errors, ideal uniform query]

A fixed false slab suffices even when every residual depends on z.
The label error cannot depend on the fresh mixing scalar.
-/
theorem mix {m : ℕ} (e : F → Row k → F) (j : Row k)
    (b : Finset F) (small : bound (Q F) m b)
    (detect : ∀ z, e z j = 0 → z ∈ b) (h : F → (Fin k → F) → F)
    (s : Finset ((F × (Fin k → F)) × F))
    (pass : ∀ y ∈ s, h y.1.1 y.1.2 + y.2 * ∑ i, e y.1.1 i * eqWeight y.1.2 i = 0) :
    bound (Q F) (m+k+1) s := by
  classical
  let t := univ.filter (fun x : F × (Fin k → F) => ∑ i, e x.1 i * eqWeight x.2 i = 0)
  have cap : bound (Q F) (m+k) t := ChunkedResidues.combine t e b m small
    (fun x _ all => detect x.1 (all j)) (fun _ hx => (mem_filter.mp hx).2)
  refine Suffix.join s t _ _ _ cap ?_
  intro x hx
  have ne : (∑ i, e x.1 i * eqWeight x.2 i) ≠ 0 :=
    fun eq => hx (mem_filter.mpr ⟨mem_univ _,eq⟩)
  have le : (sectionAt s x).card ≤ 1 := by
    apply card_le_one.mpr
    intro a ha b' hb
    apply mul_right_cancel₀ ne
    exact add_left_cancel ((pass (x,a) (mem_filter.mp ha).2).trans
      (pass (x,b') (mem_filter.mp hb).2).symm)
  rw [bound,Q,one_mul]
  simpa using Nat.mul_le_mul_right (Fintype.card F) le

open ShiftWork
omit [DecidableEq F] in
/--
id: F5560
from: [I0745, F1333, F5559]
keywords: [shared query, 22 bits, slab degree, local pricing]

One joint ideal query with at most forty slab coordinates and one
independent label mixer. This excludes the subsequent reductions.
-/
theorem price (size : Q F = order) (s : Finset ((F × (Fin k → F)) × F))
    (small : bound (Q F) (2*(2^28+2^17)-1+k+1) s) (hk : k ≤ 40) :
    bound (2^120) 1 (allowed s 22) := by
  refine protect s small (Fintype.card_pos (α := F)) ?_
  rw [size]
  unfold priced order
  omega

end Akita.RootResiduals
