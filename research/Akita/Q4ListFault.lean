import Akita.Q4List

/-! I0790. Prices of the whole challenge block preceding the cross
total and the scalar following it. -/
namespace Akita.Q4ListFault
open Finset Q4Tape Q4Bilinear ChallengeRuns Suffix
noncomputable section
variable {I J F : Type} {Ω : Type*} [Field F]
structure Discrepancy (I J F : Type) where
  score : I → J → F
  err : J → F
  norm : J → F

abbrev Tags (I J F : Type) := Coins I J F × (J → F)
variable (d : Discrepancy I J F)
def Exact :=
  (∀ i j, d.score i j=0) ∧ (∀ j, d.err j=0) ∧ (∀ j, d.norm j=0)

variable [Fintype I] [Fintype J]
def Detected (x : Tags I J F) :=
  mix d.score x.1=0 ∧ AffineBatch.form d.err x.2=0 ∧ AffineBatch.form d.norm x.2=0
def Equation (x : Tags I J F) (u z c : F) :=
  mix d.score x.1+u*AffineBatch.form d.err x.2+z*c-z^2*(u*AffineBatch.form d.norm x.2)=0

variable [Fintype F] [DecidableEq I] [DecidableEq J] [DecidableEq F]

/--
id: F6062
from: [I0790, F1520, F1521, F6037]
keywords: [disjoint weights, common time vector, score tags, joint price, maximum]

Select an incorrect entry before either vector. The score grid
costs two units. Both time checks together cost one unit. Testing
all three in one block costs at most two.
-/
theorem select (bad : ¬Exact d) (s : Finset (Tags I J F)) (ok : ∀ x ∈ s, Detected d x) :
    bound (Q F) 2 s := by
  by_cases b : ∀ i j, d.score i j=0
  · have t : (∃ j, d.err j ≠ 0) ∨ ∃ j, d.norm j ≠ 0 := by
      by_contra! z
      exact bad ⟨b,z⟩
    have aux (e : J → F) (h : ∃ j, e j≠0) (z : ∀ x ∈ s, AffineBatch.form e x.2=0) :
        bound (Q F) 2 s := by
      obtain ⟨j,hj⟩ := h
      exact Entry.weaker (right (fun _ : Coins I J F => 0) _ (affine e j hj) 0 s
        fun x hx => by dsimp only; rw [z x hx,add_zero,add_zero]) (by decide)
    rcases t with t|t
    · exact aux _ t fun x hx => (ok x hx).2.1
    · exact aux _ t fun x hx => (ok x hx).2.2
  push Not at b
  obtain ⟨i,j,h⟩ := b
  exact disjoint (mix d.score) (fun _ : J → F => 0) (b:=1)
    (Or.inl (protectedMix _ i j h)) 0 s fun x hx => by dsimp only; rw [(ok x hx).1,add_zero,add_zero]

variable [Fintype Ω] {P : Ω → Prop}
variable (v : Ω → Discrepancy I J F)

/--
id: F6063
from: [I0790, F5891, F6062]
keywords: [flattened scores, time weights, simultaneous coefficients, tape]

The full discrepancy is fixed before the three vectors. No
condition is imposed on the later choice of cross total here.
-/
theorem vectors (x : Draw Ω (Tags I J F)) (early : Fixed x v) :
    Cost (Q F) 2 (fun w => Detected (v w) (x.get w)) (fun w => Exact (v w)) := by
  apply exchange x
  intro w s hit
  by_cases b : Exact (v w)
  · have h : s=∅ := eq_empty_of_forall_notMem fun y hy =>
      (hit y hy).2 (by rw [early]; exact b)
    simp [bound,h]
  refine select _ b s fun y hy => ?_
  have t := (hit y hy).1
  rwa [early,x.read] at t

omit [DecidableEq I] [DecidableEq J] in
/--
id: F6064
from: [I0790, F5891, F5488]
keywords: [fresh scalars, adaptive cross term, polynomial separation, shared time projection]

The coefficient of degree one may adapt to u and all earlier
weights. It must remain fixed when z alone is replaced.
-/
theorem scalars (x : Ω → Tags I J F) (r : Draw Ω (F × F))
    (f : Fixed r v) (g : Fixed r x) (c : Ω → F)
    (prior : ∀ w, ∃ k : F → F, ∀ u z, c (r.put w (u,z))=k u)
    (ok : ∀ w, P w → Equation (v w) (x w) (r.get w).1 (r.get w).2 (c w)) :
    Cost (Q F) 3 P (fun w => Detected (v w) (x w)) := by
  apply exchange r
  intro w s hit
  by_cases h : Detected (v w) (x w)
  · have empty : s=∅ := eq_empty_of_forall_notMem fun a ha =>
      (hit a ha).2 (by rw [f,g]; exact h)
    simp [bound,empty]
  unfold Detected at h
  push Not at h
  obtain ⟨k,b⟩ := prior w
  refine ScreenProduct.risk (mix (v w).score (x w).1) (AffineBatch.form (v w).err (x w).2)
    (AffineBatch.form (v w).norm (x w).2) (by tauto) k s ?_
  intro u z hz
  have e := ok _ (hit (u,z) hz).1
  rw [f,g,r.read,b] at e
  exact e

end
end Akita.Q4ListFault
