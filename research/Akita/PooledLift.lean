import Akita.CenteredLift

/-! I0706. A local implication only below a threshold can suffice
for a whole group of integer checks with one modular aggregate. -/
namespace Akita.PooledLift
open Finset
variable {I : Type*} {P : ℕ}

/--
id: F5144
from: [I0500, I0659, I0706, F3385, F3386, F4510, E05017, E05019]
keywords: [self enforcing floor, centered charge, pooled guard, conditional implication]

The charge may initially be signed. Any negative term would
already be small enough to obtain the assertion that excludes it.
-/
theorem nonnegative (c W : ℤ) (ok : Prop)
    (hw : 0<W) (small : c<W → ok) (floor : ok → 0≤c) : 0≤c := by
  by_contra! h
  exact (not_le.mpr h) (floor (small (h.trans hw)))

/--
id: F5145
from: [I0500, I0659, I0706, F3385, F3386, F4510, F5144, E05017, E05019]
keywords: [grouped lift, modular sum, nonnegative charges, threshold]

Recover the aggregate, each individual bound and every local assertion.
Only the total needs an unconditional upper bound.
-/
theorem recover (s : Finset I) (c : I → ℤ) (ok : I → Prop) (W y : ℤ)
    (small : ∀ i ∈ s, c i<W → ok i) (floor : ∀ i ∈ s, ok i → 0≤c i)
    (raw : ∑ i ∈ s, c i < P) (room : W≤P) (hy : 0≤y ∧ y<W)
    (eq : ((∑ i ∈ s, c i : ℤ) : ZMod P)=(y : ZMod P)) :
    ∑ i ∈ s, c i=y ∧ ∀ i ∈ s, c i≤y ∧ ok i := by
  have pos (i) (h : i ∈ s) :=
    nonnegative _ _ _ (hy.1.trans_lt hy.2) (small i h) (floor i h)
  have total : 0≤∑ i ∈ s, c i := sum_nonneg pos
  have e : ∑ i ∈ s, c i=y := by
    apply CenteredLift.distance _ _ 1 y (by decide) eq
    rw [one_mul,one_mul,sub_self,abs_zero,add_zero,one_mul,abs_lt]
    omega
  refine ⟨e,fun i h => ?_⟩
  have u : c i≤y := (single_le_sum pos h).trans_eq e
  exact ⟨u,small i h (u.trans_lt hy.2)⟩

/--
id: F5146
from: [I0500, I0706, F3386, F5144, F5145, E05017, E05019]
keywords: [pooled certificate, completeness, variable local budgets, one modular sum]

When all honest charges fit in aggregate, one bounded residue
is equivalent to the conjunction of local assertions.
-/
theorem iff_all (s : Finset I) (c : I → ℤ) (ok : I → Prop) (W : ℤ)
    (small : ∀ i ∈ s, c i<W → ok i) (floor : ∀ i ∈ s, ok i → 0≤c i)
    (raw : ∑ i ∈ s, c i < P) (room : W≤P)
    (fits : (∀ i ∈ s, ok i) → ∑ i ∈ s, c i<W) :
    (∃ y : ℤ, (0≤y ∧ y<W) ∧ ((∑ i ∈ s, c i : ℤ) : ZMod P)=(y : ZMod P)) ↔
      ∀ i ∈ s, ok i := by
  constructor
  · rintro ⟨y,hy,eq⟩ i hi
    exact ((recover _ _ _ _ _ small floor raw room hy eq).2 i hi).2
  · intro h
    exact ⟨_,⟨sum_nonneg fun i hi => floor i hi (h i hi),fits h⟩,rfl⟩

end Akita.PooledLift
