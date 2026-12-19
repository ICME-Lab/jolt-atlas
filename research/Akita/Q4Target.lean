import Akita.Q4Guarded

/-! I0803. Explicit sufficient assumptions on logical attempts.
The presence of a work nonce is never the sole premise of a rate. -/
namespace Akita.Q4Target
open Finset Suffix WorkPasses Q4Credit Q4Attempts Q4Guarded
noncomputable section
variable {Ω H J K : Type*} [Fintype Ω] [DecidableEq Ω]
  [Fintype H] [DecidableEq H] [Fintype K] [DecidableEq K]
  [Fintype J] [DecidableEq J]
variable {w n r : ℕ} {P R : ℕ → Finset Ω} {view : ℕ → Ω → H} {later : ℕ → Ω → K}
variable (E G : ℕ → Finset Ω) (v : ℕ → Ω → J) (C S : Finset Ω)

structure Charges (w n r : ℕ) : Prop where
  price : Prices E G v denom w 232 r
  last : C.card*denom ≤ (7359+421*r)*(long n G w).card
  cover : S ∩ long n G w ⊆ (range w).biUnion E ∪ C

def Core (w : ℕ) (bad : Finset Ω) :=
  bound (denom*2^153) (232*w*2^153+denom) bad

/--
id: F6416
from: [I0803, F6405, F6409, F6410, F6415]
keywords: [512 cutoff, distinct work, positive curve, verifier, conditional application]

Allow a full native rate of up to 119 at all selected slots.
Short paths need 400 distinct passes in all, with earlier and
verifier attempts satisfying the same conditional pass ceiling.
-/
theorem momentCase (a : Attempts P view 512) (b : Attempts R later 77)
    (u : Charges E G v C S w 512 r) (t : r≤119)
    (h : ∀ x ∈ S, x ∉ long 512 G w →
      ∃ j, 400 ≤ passes P 512 x+j ∧ ∀ i<j, x ∈ R i) :
    Core w S := by
  refine Q4Credit.single E G v u.price C S u.last (by omega) u.cover ?_
  · apply Q4Attempts.scarce a b
    intro x hx
    exact h x (mem_sdiff.mp hx).1 (mem_sdiff.mp hx).2

/--
id: F6417
from: [I0803, F6406, F6409, F6410, F6415]
keywords: [324 cutoff, final verification, simpler sufficient conditions, 91 units]

A smaller selected rate permits omitting the preverification
moment bound. Even universal success of the prior selected
attempts would leave 77 new passes on these short executions.
-/
theorem directCase (b : Attempts R later 77)
    (u : Charges E G v C S w 324 r) (t : r≤91)
    (h : ∀ x ∈ S, x ∉ long 324 G w →
      ∃ j, 400 ≤ passes G w x+j ∧ ∀ i<j, x ∈ R i) :
    Core w S := by
  refine Q4Credit.single E G v u.price C S u.last (by omega) u.cover ?_
  · refine LaneBudget.reprice (q:=2^154) (d:=1) _ (by decide) ?_ (by decide)
    apply Q4Attempts.simple b
    intro x hx
    obtain ⟨p,e⟩ := mem_sdiff.mp hx
    obtain ⟨j,l,f⟩ := h x p e
    have a : passes G w x<324 := by
      by_contra! d
      exact e (mem_filter.mpr ⟨mem_univ _,d⟩)
    exact ⟨_,j,a,l,f⟩

/--
id: F6418
from: [I0803, F4081, F4083, F6416, F6417]
keywords: [SNARK work factor, 120 bits, 100 bits, shared terms, logical cost]

Sufficient linear comparisons for all positive original budgets,
conditional on the respective common allowance, the local rate
assumptions and the short and long coverage. No assertion about
the actual size of the common term is made.
-/
theorem compare (bad common : Finset Ω) (p : 1≤w) (h : Core w (bad \ common)) :
    (bound denom (23*w) common → bound (2^120) w bad) ∧
    (bound denom (268435223*w) common → bound (2^100) w bad) := by
  exact ⟨fun a => WorkLevel.threshold (q:=denom) (d:=232) (D:=255) _ _ (by decide) p h a le_rfl (by decide),
    fun a => WorkLevel.threshold (q:=denom) (d:=232) (D:=268435455) _ _ (by decide) p h a le_rfl (by decide)⟩

/--
id: F6419
from: [I0803, F4080, F6418]
keywords: [residual probability, 2^64 logical attempts, work curve, denominator]

The same comparisons imply 56 and 36 residual bits respectively
at this one effort. The converse does not follow from this test.
-/
theorem exampleBudget (bad common : Finset Ω) (h : Core (2^64) (bad \ common)) :
    (bound denom (23*2^64) common → bound (2^56) 1 bad) ∧
    (bound denom (268435223*2^64) common → bound (2^36) 1 bad) := by
  have a := compare (w:=2^64) bad common (by decide) h
  exact ⟨fun t => (WorkLevel.residual bad (by decide : 64≤120)).mp (a.1 t),
    fun t => (WorkLevel.residual bad (by decide : 64≤100)).mp (a.2 t)⟩

end
end Akita.Q4Target
