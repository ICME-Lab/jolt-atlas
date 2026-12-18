import Akita.EntryPrices
import Akita.Reciprocals

/-! I0784. A common multilinear point followed by independent
coefficients. The previous residual may depend on the point. -/
namespace Akita.Q4Projection
open Finset RowCheck Suffix EntryPrices
variable {F I : Type*} [Field F] [Fintype F] [DecidableEq F]
  [Fintype I] [DecidableEq I] {n : ℕ}

noncomputable def mix (old : V F n → F) (e : I → Row n → F)
    (r : V F n) (x : I → F) :=
  old r+AffineBatch.form (fun i => project (e i) r) x

/--
id: F5883
from: [I0784, F0534, F0945, F1487]
keywords: [table tests, common multilinear point, independent labels, fixed violation, adaptive offset]

A single fixed wrong cell suffices to price a family of tables.
The offset may depend on the common point, but must be fixed before
the independent coefficients. The number of tables is immaterial.
-/
theorem cost (old : V F n → F) (e : I → Row n → F)
    (bad : (∀ r, old r≠0) ∨ ∃ i j, e i j≠0) (s : Finset (V F n × (I → F)))
    (ok : ∀ p∈s, mix old e p.1 p.2=0) : bound (Q F) (n+1) s := by
  by_cases h : ∃ i j, e i j≠0
  · obtain ⟨i,j,w⟩ := h
    let rare := univ.filter fun r => project (e i) r=0
    refine join s rare _ n 1 (oneBlock (e i) j w (Equiv.refl _) _ (fun _ a =>
      (mem_filter.mp a).2)) ?_
    intro r hr
    have ne : project (e i) r≠0 := fun b => hr (mem_filter.mpr ⟨mem_univ _,b⟩)
    exact Reciprocals.affine (old r) (fun t => project (e t) r) i ne _ (fun _ a => ok _ (mem_filter.mp a).2)
  have pos := bad.resolve_right h
  push Not at h
  have empty : s=∅ := by
    apply eq_empty_of_forall_notMem
    intro p hp
    apply pos p.1
    have z := ok _ hp
    change old p.1+∑ i, p.2 i*project (e i) p.1=0 at z
    simpa only [project,h,zero_mul,sum_const_zero,mul_zero,add_zero] using z
  simp [bound,empty]

/--
id: F5884
from: [I0784, F5883, F0534]
keywords: [residual propagation, stopping time, absorption, zero tables]

If the tables are right a previous discrepancy survives without
another loss. Otherwise the fresh common point and labels suffice.
-/
theorem survive {A : Type*} [Fintype A] [DecidableEq A] (old : F)
    (e : I → Row n → F) (bad : old≠0 ∨ ∃ i j, e i j≠0)
    (m : ℕ) (s : Finset ((V F n × (I → F)) × A))
    (tail : ∀ p, mix (fun _ => old) e p.1 p.2≠0 → bound (Q F) m (sectionAt s p)) :
    bound (Q F) (n+1+m) s := by
  let rare := univ.filter fun p : V F n × (I → F) => mix (fun _ => old) e p.1 p.2=0
  refine join s rare _ _ _ (cost _ e (bad.imp_left fun h _ => h) _
    (fun _ a => (mem_filter.mp a).2)) ?_
  exact fun p hp => tail p (fun w => hp (mem_filter.mpr ⟨mem_univ _,w⟩))

end Akita.Q4Projection
