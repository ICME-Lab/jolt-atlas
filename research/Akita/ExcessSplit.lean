import Akita.SafeOrigin

/-! I0675. Two integer thresholds replace the entire coefficient search
for two one-sided tests with equal input caps. -/
namespace Akita.ExcessSplit
open Finset CappedMass SafeOrigin AxisGrid
variable {I : Type*} [Fintype I]

def left (l t : ℤ) := max (l-t) 0
def right (u p s : ℤ) := max (p-u-s) 0
def room (l u p t s : ℤ) :=
  pick l u (max t (p-s)) - pick l u t

/--
id: F4631
from: [I0675, F4622, E04765]
keywords: [clipped threshold, exchange interval, mandatory excess, minimum sum]

The unavoidable costs are lower bounds on both excesses. Their
sum plus the transferable amount is a lower bound on the total.
-/
theorem minimum (l u p t s z : ℤ) (lz : l ≤ z) (zu : z ≤ u) :
    left l t ≤ max (z-t) 0 ∧ right u p s ≤ max (p-z-s) 0 ∧
    left l t + right u p s + room l u p t s ≤ max (z-t) 0 + max (p-z-s) 0 := by
  unfold left right room pick
  omega

/--
id: F4632
from: [I0675, F4622, E04765]
keywords: [interval allocation, exact transfer, optimal code, integer movement]

Every unit of movement along the clipped segment increases the
first excess by one and decreases the other by one.
-/
theorem step (l u p t s a : ℤ) (lu : l ≤ u) (ha : 0 ≤ a) (cap : a ≤ room l u p t s) :
    let z := pick l u t + a
    (l ≤ z ∧ z ≤ u) ∧ max (z-t) 0 = left l t + a ∧
      max (p-z-s) 0 = right u p s + room l u p t s - a := by
  dsimp only
  unfold room pick at cap
  unfold left right room pick
  omega

def pass (l u p : I → ℤ) (t s A B : ℤ) :=
  let L := ∑ i, left (l i) t
  let R := ∑ i, right (u i) (p i) s
  let C := ∑ i, room (l i) (u i) (p i) t s
  L ≤ A ∧ R ≤ B ∧ L+R+C ≤ A+B

def cost (z : I → ℤ) (t : ℤ) := ∑ i, max (z i-t) 0

/--
id: F4633
from: [I0675, F4617, F4631, F4632, E04764, E04765]
keywords: [eliminate coefficients, pair of budgets, exact split, simultaneous feasibility]

At two given thresholds just three inequalities decide feasibility
under arbitrary independent coefficient bounds.
-/
theorem split (l u p : I → ℤ) (t s A B : ℤ) (box : ∀ i, l i ≤ u i) :
    (∃ z, (∀ i, l i ≤ z i ∧ z i ≤ u i) ∧ cost z t ≤ A ∧ cost (p-z) s ≤ B) ↔
      pass l u p t s A B := by
  unfold pass cost
  simp only [Pi.sub_apply]
  constructor
  · rintro ⟨z,hz,ha,hb⟩
    have h (i : I) := minimum _ _ (p i) t s _ (hz i).1 (hz i).2
    refine ⟨(sum_le_sum fun i _ => (h i).1).trans ha,
      (sum_le_sum fun i _ => (h i).2.1).trans hb,?_⟩
    apply le_trans _ (add_le_add ha hb)
    simp only [← sum_add_distrib]
    exact sum_le_sum fun i _ => (h i).2.2
  · rintro ⟨ha,hb,hc⟩
    let r (i : I) := room (l i) (u i) (p i) t s
    let m := min (A - ∑ i, left (l i) t) (∑ i, r i)
    have nn (i : I) : 0 ≤ r i := by unfold r room pick; omega
    have le : 0 ≤ m := le_min (sub_nonneg.mpr ha) (sum_nonneg fun i _ => nn i)
    obtain ⟨a,aa,_⟩ := fill r (fun _ => 0) m nn le (min_le_right _ _)
    have good (i : I) := step _ _ (p i) t s (a i) (box i) (aa.1 i).1 (aa.1 i).2
    refine ⟨fun i => pick (l i) (u i) t + a i,fun i => (good i).1,?_,?_⟩
    · simp_rw [fun i => (good i).2.1]
      rw [sum_add_distrib,aa.2]
      unfold m
      omega
    · simp_rw [fun i => (good i).2.2]
      rw [sum_sub_distrib,sum_add_distrib,aa.2]
      unfold m r
      omega

def bounded (h M H : ℤ) (z : I → ℤ) :=
  ∀ x, row (fun _ => h) M x → dot x z ≤ H

/--
id: F4634
from: [I0675, F4619, E04764]
keywords: [equal activation caps, threshold allowance, Euclidean division, aggregate error]

A common cap h leaves an integral allowance after charging
the threshold. No divisibility assumption is needed.
-/
theorem allowance (z : I → ℤ) (h M H : ℤ) (hh : 0 < h) (lo : 0 < M)
    (hi : M ≤ ∑ _i : I, h) :
    bounded h M H z ↔ ∃ t, cost z t ≤ (H-M*t)/h := by
  unfold bounded
  rw [certificate _ _ _ _ (fun _ => hh.le) lo hi]
  apply exists_congr
  intro t
  unfold price cost
  rw [← mul_sum, Int.le_ediv_iff_mul_le hh,mul_comm h]
  omega

/--
id: F4635
from: [I0675, F4633, F4634, E04765]
keywords: [quantization feasibility, weighted error, signed column, equal caps, two thresholds]

For all admissible inputs, simultaneous upper bounds on the
stored product and its discarded part have a two-scalar certificate.
-/
theorem joint (l u p : I → ℤ) (h M H E : ℤ) (box : ∀ i, l i ≤ u i)
    (hh : 0 < h) (lo : 0 < M) (hi : M ≤ ∑ _i : I, h) :
    (∃ z, (∀ i, l i ≤ z i ∧ z i ≤ u i) ∧ bounded h M H z ∧ bounded h M E (p-z)) ↔
      ∃ t s, pass l u p t s ((H-M*t)/h) ((E-M*s)/h) := by
  constructor
  · rintro ⟨z,hz,h1,h2⟩
    obtain ⟨t,ht⟩ := (allowance _ _ _ _ hh lo hi).mp h1
    obtain ⟨s,hs⟩ := (allowance _ _ _ _ hh lo hi).mp h2
    exact ⟨t,s,(split _ _ _ _ _ _ _ box).mp ⟨z,hz,ht,hs⟩⟩
  · rintro ⟨t,s,ok⟩
    obtain ⟨z,hz,h1,h2⟩ := (split _ _ _ _ _ _ _ box).mpr ok
    exact ⟨z,hz,(allowance _ _ _ _ hh lo hi).mpr ⟨t,h1⟩,
      (allowance _ _ _ _ hh lo hi).mpr ⟨s,h2⟩⟩

end Akita.ExcessSplit
