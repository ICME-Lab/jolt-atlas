import Akita.Q4Interim

/-! I0799. The new assignment of the count arrays and two different
terminal times. This module does not describe a Q4Head38 packet. -/
namespace Akita.Q4Revised
open Q4Tape Q4Bill Q4Field Q4LastTag Q4Signed Q4Finish Q4End Suffix
open scoped Q4Field
noncomputable section

variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I]
variable (s : Lane k Ω I) (m : Changes Ω) (f : Ω → File)
structure Setup (P : Ω → Prop) : Prop where
  o : Q4Forest.ordered s.b
  b : Q4Body.Shared s.b P
  a : Q4First.Ready s.b.r.b s.b.range P
  z : Q4LastTag.Ready s.b m
  t : Q4Route.Packet s.t
  r : Q4Return.Ready s.b.pr s.r
  q : Packet s.q.trace

structure Placed (w : Ω) : Prop where
  b : Q4Body.Links s.b w
  range : s.b.pr.old w=earlyTotal s.b m w
  h : hist s w
  model : Q4Low.linked s.t s.q.model s.edits w
  p : prior s w
  r : Q4Return.placed s.b.pr (eta s) (later s) s.r w
  old : m.old w=applied s w
  file : uses (f w) s.q.trace w

structure Wire (w : Ω) : Prop where
  range : Q4First.equations s.b.r.b w
  prefixCheck : Q4Implicit.checked s.b.pr w
  vote : s.b.v.m.t w=s.b.v.m.u w*s.b.v.m.v w
  denom : ∀ j, (s.b.r.b.q w j).2≠0
  heads : s.b.m.m.m.t w=s.b.m.m.m.u w*s.b.m.m.m.v w
  row : cubic s w
  product : Q4Signed.product s.q.trace w

def Input (P : Ω → Prop) (w : Ω) :=
  P w ∧ Wire s w ∧ Placed s m f w ∧ Opened s.q w
def paid (w : Ω) := Low s.q w → Q4Physical.charge s f w=mixed s.b m w
def Cleared (w : Ω) := Low s.q w ∧ cleared s.b m w
def Closed (w : Ω) := cleared s.b m w ∧ Q4End.Closed s w

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6340
from: [I0799, F6233, F6265, F6333]
keywords: [delayed price, signed check, three openings, genuine count leaves]

The same three scalar evaluations now suffice to recover both
count prices and the old scalar. No direction or range assertion
enters this reduction.
-/
theorem signed (r : Setup s m P)
    (ok : ∀ w, S w → Input s m f P w ∧ paid s m f w) :
    Cost (Q E) 83 S (Cleared s m) := by
  have h : Cost (Q E) 68 S (Signed s) := by
    apply queries s.q r.q
    intro w g
    obtain ⟨⟨_,u,l,q⟩,_⟩ := ok w g
    exact ⟨q,u.product,evaluation _ _ _ l.file⟩
  apply (Q4Merge.keep h (fun _ t => t)).chain (k:=15)
  apply (Q4LastTag.late s.b m r.z).map
  intro w g bad
  obtain ⟨⟨_,_,l,_⟩,p⟩ := ok w g.1
  refine ⟨(p g.2.1).symm.trans ?_,fun t => bad ⟨g.2.1,t⟩⟩
  have t := g.2.2
  rw [Q4Signed.residual,l.file.2.1] at t
  exact t

/--
id: F6341
from: [I0799, F6183, F6215, F6235, F6236, F6340]
keywords: [changed packet, row restoration, two matrix delays, count claims]

No matrix or direction-row transition changes. Retain all
delayed checks until the word branch is selected.
-/
theorem close (r : Setup s m P)
    (ok : ∀ w, S w → Input s m f P w ∧ paid s m f w) :
    Cost (Q E) 244 S (Closed s m) := by
  let A := fun w => S w ∧ Cleared s m w
  let B := fun w => A w ∧ Rows s w
  have h : Cost (Q E) 83 S A := Q4Merge.keep (signed s m f r ok) (fun _ h => h)
  have d : Cost (Q E) 70 A B := by
    have t := Q4Return.cost s.b.pr (eta s) (later s) s.r r.r (P:=A) (by
      intro w g
      obtain ⟨⟨_,u,l,_⟩,_⟩ := ok w g.1
      refine ⟨l.r,u.row,?_⟩
      rw [Q4Cubic.prior,l.r.2.2.2.2]
      exact l.old.symm.trans g.2.2.1)
    apply t.map
    intro w g bad
    have l := (ok w g.1).1.2.2.1
    exact ⟨g,fun v => bad ⟨g,(restore s w l.b l.p l.model g.2.1).symm.trans v.1,v.2⟩⟩
  apply (h.chain d).chain (k:=91)
  apply (Q4Route.cost s.t r.t).map
  intro w g bad
  have l := (ok w g.1.1).1.2.2.1
  exact ⟨g.2.1,fun v => bad ⟨g.1.2.2,(cancel s w l.p).symm.trans v,g.2.2⟩⟩

/--
id: F6342
from: [I0778, I0799, F6281, F6339, F6341]
keywords: [revised protocol, one application, no early label hypothesis, conditional soundness, ideal tape]

The revised application reaches the complete deterministic claim
without assuming stable labels. The new source placement, signed
charges, freshness and genuine scalar openings remain hypotheses.
This is not a theorem about deployed bytes or Fiat-Shamir.
-/
theorem cost (r : Setup s m P)
    (ok : ∀ w, S w → Input s m f P w ∧ paid s m f w) :
    Cost (Q E) 3119056981 S (Conclusion s) := by
  apply (Q4Merge.keep (close s m f r ok) (fun _ g => g)).chain (k:=3119056737)
  apply Q4Interim.cost s.b m r.b r.a r.z
  intro w g
  obtain ⟨⟨p,c,l,_⟩,_⟩ := ok w g.1
  have denom := (Q4Forest.guards _ w l.b r.o.1).mpr c.denom
  exact ⟨⟨p,⟨c.prefixCheck,c.vote,denom,c.heads⟩,l.b⟩,
    g.2.1.2.2,g.2.1.2.1,g.2.2.1,l.range,c.range,g.2.2.2⟩

end
end Akita.Q4Revised
