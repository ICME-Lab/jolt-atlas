import Akita.Q4Stage

/-! I0792. Recover all row equations while retaining the scalar
that came from the prefix and the previous layers. -/
namespace Akita.Q4RowProbe
open Q4Tape Q4Field Q4Stage Q4Cubic Q4Sheet Q4Formula Suffix Finset
open scoped Q4Field
noncomputable section

abbrev Coins := Point × Tags
variable {Ω : Type*} {P : Ω → Prop}
variable (x : Draw Ω Coins) (v : Ω → Place → Terms)
def offset (b : Tape Ω) (w : Ω) :=
  b.old w+contribution (v w) (b.a w).z (b.a w).rho (b.a w).eta

structure Setup (b : Tape Ω) : Prop where
  prior : Fixed x (offset v b)
  table : Fixed x (fun w => Q4Stage.errors (v w))
  run : Packet b

def Placed (b : Tape Ω) (w : Ω) :=
  Layout (b.a w) (v w) (x.get w).1 ∧ (b.a w).tags=(x.get w).2

variable [Fintype Ω]

/--
id: F6148
from: [I0792, F5883, F5891, F6145, F6147]
keywords: [probe, all rows, residual, fixed entries, joint tags]

Test the entire family against one prior scalar, even when the
successful event is determined only after the final openings.
-/
theorem rows (c : Ω → E) (fc : Fixed x c)
    (fd : Fixed x (fun w => Q4Stage.errors (v w)))
    (ok : ∀ w, P w → c w+weighted (v w) (x.get w).1 (x.get w).2=0) :
    Cost (Q E) 18 P (fun w => c w=0 ∧ ∀ u i, Q4Clauses.vec (v w u).data i=0) := by
  suffices h : Cost (Q E) 18 P (fun w => c w=0 ∧ ∀ i j, Q4Stage.errors (v w) i j=0) from
    h.map fun w p n => ⟨p,fun z => n ⟨z.1,recover _ z.2⟩⟩
  apply exchange x
  intro w u hit
  have d (a) : Q4Stage.errors (v (x.put w a))=Q4Stage.errors (v w) := fd w a
  by_cases good : c w=0 ∧ ∀ i j, Q4Stage.errors (v w) i j=0
  · have empty : u=∅ := by
      apply eq_empty_of_forall_notMem
      intro a ha
      apply (hit a ha).2
      rw [fc,d a]
      exact good
    simp [bound,empty]
  push Not at good
  apply Q4Projection.cost (fun _ => c w) (Q4Stage.errors (v w))
  · by_cases zero : c w=0
    · exact .inr (good zero)
    exact .inl fun _ => zero
  intro a ha
  have h := ok _ (hit a ha).1
  unfold weighted at h
  rw [fc,d a,x.read] at h
  exact h

/--
id: F6149
from: [I0792, F6142, F6146, F6148]
keywords: [cubic probe, all 24 identities, accumulator, 70 units]

The scalar can include earlier postponed costs. None of the
terms of its total can depend on the 41 fresh entries.
-/
theorem cost (b : Tape Ω) (s : Setup x v b)
    (ok : ∀ w, P w → Placed x v b w ∧ passed b w) :
    Cost (Q E) 70 P (fun w => offset v b w=0 ∧ ∀ u i, Q4Clauses.vec (v w u).data i=0) := by
  apply Cost.chain (Q4Merge.keep (Q4Cubic.cost (P:=P) b s.run
    (fun w p => (ok w p).2)) (fun _ p => p)) (k:=18)
  apply rows x v _ s.prior s.table
  intro w h
  obtain ⟨ly,t⟩ := (ok w h.1).1
  have z := h.2
  rw [equal _ _ _ ly,t,← add_assoc] at z
  exact z

end
end Akita.Q4RowProbe
