import Akita.Q4First

/-! I0799. Keep the two word prices early. The new late block
certifies 33 reconstruction arrays and two delayed count leaves. -/
namespace Akita.Q4LastTag
open Q4Field Q4Tape Q4Recover Q4Body Q4First EntryPrices Suffix RowCheck
open scoped Q4Field
noncomputable section

abbrev Family := Bool ⊕ Axis
abbrev Fresh := V E 14 × (Family → E)
variable {Ω : Type*} {k : ℕ}
structure Changes (Ω : Type*) where
  start : Draw Ω (V E 2)
  finish : Draw Ω Fresh
  old : Ω → E

variable (s : Lane k Ω) (m : Changes Ω)
def data (w : Ω) := Q4Raw.ext (s.r.a w).x
def earlyTotal (w : Ω) := AffineBatch.form (err s.r.b s.range w) (m.start.get w)
def rows (w : Ω) : Family → Row 14 → E
  | .inl i => fun _ => digit s.r.b s.range w i
  | .inr j => fun x => inc (check (s.r.b.z w) (data s w) j ((Q4Bits.cube 14).symm x))
def mixed (w : Ω) :=
  Q4Projection.mix (fun _ => m.old w) (rows s w) (m.finish.get w).1 (m.finish.get w).2
def rebuiltAt (w : Ω) := rebuilt (s.r.b.z w) (data s w)
def counts (w : Ω) := ∀ i, digit s.r.b s.range w i=0
def cleared (w : Ω) := m.old w=0 ∧ counts s w ∧ rebuiltAt s w

structure Ready : Prop where
  words : Fixed m.start (err s.r.b s.range)
  before : Fixed m.finish m.old
  rows : Fixed m.finish (Q4LastTag.rows s)

/--
id: F6330
from: [I0799, F5883, F6161, F6298, F6299]
keywords: [common probe, 35 labels, two constants, 14 coordinates]

The same probe covers all cells. Count errors are constant
functions. Their projection is the original undiscounted error.
-/
theorem point (w : Ω) (i : Bool) (x : V E 14) :
    project (rows s w (.inl i)) x=digit s.r.b s.range w i := by
  exact (neg_add_eq_zero.mp (cancellation (digit s.r.b s.range w i) x)).symm

/--
id: F6331
from: [I0799, F5917, F6161, F6330]
keywords: [all reconstructions, count leaves, shared labels, direct coordinates]

Recover all posted obligations on the original signed cells.
-/
theorem recover (w : Ω) (e : ∀ i j, rows s w i j=0) :
    counts s w ∧ rebuiltAt s w := by
  refine ⟨fun i => e (.inl i) (fun _ => false),?_⟩
  intro i j
  have h := e (.inr i) (Q4Bits.cube 14 j)
  simp only [rows,Equiv.symm_apply_apply] at h
  exact constants.1 (h.trans (map_zero inc).symm)

/--
id: F6332
from: [I0799, F6298, F6299, F6331]
keywords: [independent direction, conditional, label stability, typed overflow]

On the good-count branch, the late price is enough to remove
the dictionary premise. The word range has not been used.
-/
theorem stable (w : Ω) (g : condition s.r.b w) (r : rebuiltAt s w) :
    early s w ∧ typed (s.r.b.z w) :=
  ⟨(dictionary _ _ g.2 r).2 _,keys _ _ g.2 r⟩

variable [Fintype Ω] {P : Ω → Prop}

/--
id: F6333
from: [I0799, F5883, F5891, F6148, F6331]
keywords: [14 variables, 33 reconstruction labels, delayed leaves, old scalar]

Recover the previous charge and all delayed tests on the original
tape. The 35 labels collectively cost one unit.
-/
theorem late (r : Ready s m) :
    Cost (Q E) 15 (fun w => mixed s m w=0) (cleared s m) := by
  suffices h : Cost (Q E) 15 (fun w => mixed s m w=0)
      (fun w => m.old w=0 ∧ ∀ i j, rows s w i j=0) from
    h.map fun w g n => ⟨g,fun t => n ⟨t.1,recover s w t.2⟩⟩
  apply exchange m.finish
  intro w u hit
  by_cases ok : m.old w=0 ∧ ∀ i j, rows s w i j=0
  · have z : u=∅ := Finset.eq_empty_of_forall_notMem fun a ha =>
      (hit a ha).2 (by rw [r.before,r.rows]; exact ok)
    simp [z,bound]
  push Not at ok
  apply Q4Projection.cost (fun _ => m.old w) (rows s w)
  · by_cases e : m.old w=0
    · exact .inr (ok e)
    exact .inl fun _ => e
  intro a ha
  have h := (hit a ha).1
  rwa [mixed,r.before,r.rows,m.finish.read] at h

/--
id: F6334
from: [I0799, F6056, F6326, F6333]
keywords: [two word prices, conditional branch, first mix, signed range]

Only on the good branch are the older word tests needed.
-/
theorem words (r : Ready s m) (h : ∀ w, P w → condition s.r.b w → earlyTotal s m w=0) :
    Cost (Q E) 1 P (fun w => condition s.r.b w → err s.r.b s.range w=0) := by
  apply (Q4Merge.tags m.start (fun _ => 0) (err s.r.b s.range) (fun _ _ => rfl) r.words).map
  intro w g bad
  by_cases c : condition s.r.b w
  · exact ⟨by rw [zero_add]; exact h w g c,fun t => bad fun _ => t.2⟩
  exact (bad (fun u => (c u).elim)).elim

end
end Akita.Q4LastTag
