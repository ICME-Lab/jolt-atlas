import Akita.Q4Overlay

/-! I0791. Remove the 10080 by 1024 array from the earlier
accumulator, keeping both the range and the causal terms. -/
namespace Akita.Q4Moments
open Q4Field Q4State Q4Twist Q4Overlay Q4Tape Suffix
open scoped Q4Field
noncomputable section

variable {Ω : Type*} {n : ℕ} (a : Candidate n) (v : Weights)
def balance (prev : E) := prev-causal a v-owed a v
def partialSum (prev middle : E) (x : Seed) := prev-middle+fees x-Q4Overlay.linear a v

/--
id: F6106
from: [I0791, F6105]
keywords: [linear goal, sign, earlier residual, range and causal terms]

After substitution the discrepancy of the earlier checks is
exactly the mixed sum. The sign is that of goal minus trace.
-/
theorem restore (prev : E) (x : Seed) :
    partialSum a v prev (Q4Mixed.middle (data a v x)) x=
      balance a v prev-Q4Bilinear.mix (error a) x := by
  unfold partialSum balance
  linear_combination -(total a v x)

structure Tape (a : Ω → Candidate n) where
  x : Draw Ω Seed
  v : Ω → Weights
  prev : Ω → E
  oa : Fixed x a
  ow : Fixed x v
  op : Fixed x prev
  m : Q4Mixed.Tape Ω E 28

variable {src : Ω → Candidate n} (r : Tape src)
def layout (w : Ω) := r.m.data w=data (src w) (r.v w) (r.x.get w) ∧
  r.m.old w=partialSum (src w) (r.v w) (r.prev w) (r.m.v w 1) (r.x.get w)
def earlier (w : Ω) := balance (src w) (r.v w) (r.prev w)
def done (w : Ω) := r.m.old w=0 ∧ r.m.v w 1=Q4Mixed.middle (r.m.data w)
variable [Fintype Ω] {P : Ω → Prop}

/--
id: F6107
from: [I0791, F6038, F5917, F6103, F6106]
keywords: [adaptive coefficient, all rotary checks, one scalar, bilinear tags]

The signed term carrying the earlier discrepancies may depend on
all preceding draws. Replacement of the row clock and all head
tags leaves it and the 10321920 true field errors fixed.
-/
theorem separate (h : ∀ w, P w → layout r w ∧ done r w) :
    Cost (Q E) 2 P (fun w => earlier r w=0 ∧ Clear (src w)) := by
  have t := Q4Bilinear.recover (P:=P) r.x (fun w => -earlier r w) (fun w => error (src w))
    (fun w u => by dsimp only [earlier]; rw [r.oa,r.ow,r.op])
    (fun w u => by dsimp only; rw [r.oa])
    (by
      intro w p
      obtain ⟨⟨d,s⟩,u,b⟩ := h w p
      rw [s,b,d,restore] at u
      unfold earlier
      linear_combination -u)
  apply t.map
  intro w p bad
  refine ⟨p,fun e => bad ⟨neg_eq_zero.mp e.1,?_⟩⟩
  intro g i j
  apply Q4Field.constants.1
  rw [map_zero]
  exact e.2 (g,j) i

/--
id: F6108
from: [I0791, F6087, F6107, F5986]
keywords: [one table, 28 rounds, restored earlier goal, moment tests, adaptive suffix]

The complete table and both endpoint tags, including the
adaptive outer reports, cost 61 extension units on the ideal tape.
-/
theorem cost (run : Q4Mixed.Packet r.m)
    (ok : ∀ w, P w → layout r w ∧ Q4Mixed.passed r.m w) :
    Cost (Q E) 61 P (fun w => earlier r w=0 ∧ Clear (src w)) :=
  Q4Path.append (Q4Mixed.cost r.m run (P:=P) (fun w p => (ok w p).2))
    (separate r (P:=fun w => layout r w ∧ done r w) (fun _ h => h))
    (fun w p g => ⟨(ok w p).1,g⟩)

/--
id: F6109
from: [I0791, I0789, F6084, F6108, F6049]
keywords: [all heads, authenticated rotary, valid virtual words, semantic transfer]

The same loss suffices for all rotations on runs with checked
ranges and the physical layout. No separate charge per head.
-/
theorem certify (z : Ω → Q4Words.Source) (run : Q4Mixed.Packet r.m)
    (ok : ∀ w, P w → layout r w ∧ Q4Mixed.passed r.m w ∧
      Agrees (src w) (z w) ∧ Q4Raw.Linked (src w).x (z w) ∧ Q4Words.valid (z w)) :
    Cost (Q E) 61 P (fun w => earlier r w=0 ∧ Q4Even.Twist (src w)) := by
  apply (cost r run (P:=P) (fun w h => ⟨(ok w h).1,(ok w h).2.1⟩)).map
  intro w p bad
  obtain ⟨_,_,g,ln,v⟩ := ok w p
  exact ⟨p,fun e => bad ⟨e.1,Q4Twist.all ln v g e.2⟩⟩

end
end Akita.Q4Moments
