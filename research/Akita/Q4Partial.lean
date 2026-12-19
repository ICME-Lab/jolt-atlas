import Akita.Q4Fit

/-! I0804. Keep the unconditioned consequences of the physical
charge even on the branch where the slope has no explanation. -/
namespace Akita.Q4Partial
open Q4Field Q4Tape Q4Fit Q4Body Q4Unroll Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} [Fintype Ω] {P S : Ω → Prop}
variable (s : Lane k Ω) (p : Ω → Mask)

def Pre (w : Ω) := Q4Twist.Clear (s.r.a w) ∧ vote s w=0 ∧
  obs s.r.b.a w ∧ result s.r.b.a p w
def Seen (w : Ω) := Pre s p w ∧ Scored s w ∧ Lines s w
def Done (w : Ω) := Verified s w ∧ Q4Joined.Exact (s.r.a w) ∧ early s w

/--
id: F6438
from: [I0804, F6108, F6192, F6437]
keywords: [head reductions, true histogram, gate support, no early range premise]

Recover the head equations, prior scalar and all occurrence
support without assuming a functional dictionary.
-/
theorem recover (r : Shared s P) (d : Fixed s.r.b.a.z p)
    (ok : ∀ w, S w → Common s P w ∧ Q4Body.residual s w=0) :
    Cost (Q E) 971572087 S (Pre s p) := by
  let B := fun w => S w ∧ Q4Moments.earlier s.m w=0 ∧ Q4Twist.Clear (s.r.a w)
  have h : Cost (Q E) 61 S B := by
    apply Q4Merge.keep (Q4Moments.cost s.m r.heads (P:=S) ?_) (fun _ g => g)
    intro w t
    obtain ⟨⟨_,q,l⟩,v⟩ := ok w t
    exact ⟨l.heads,q.heads,v⟩
  have t := Q4Late.restore _ _ r.late (S:=B) (by
    intro w g
    obtain ⟨⟨z,q,l⟩,_⟩ := ok w g.1
    exact ⟨z,q.guards,l.beforeHead.symm.trans g.2.1⟩)
  apply (h.chain (Q4Merge.keep t (fun _ g => g))).chain (k:=971571199+40)
  apply (Q4Fit.read s.r.b.a p d).map
  intro w g bad
  have l := (ok w g.1.1).1.2.2
  exact ⟨g.2.2,fun a => bad ⟨g.1.2.2,l.late.symm.trans g.2.1,a⟩⟩

/--
id: F6439
from: [I0804, F6198, F6438]
keywords: [partial consequences, scores, direction equations, modular claims]

The same branch also obtains the modular score equations and the
right prefix endpoint. Integer rankings still need the word ranges.
-/
theorem seen (r : Shared s P) (d : Fixed s.r.b.a.z p)
    (ok : ∀ w, S w → Common s P w ∧ Q4Body.residual s w=0) :
    Cost (Q E) 971572138 S (Seen s p) := by
  let A := fun w => S w ∧ Pre s p w
  have h : Cost (Q E) 971572087 S A :=
    Q4Merge.keep (recover s p r d ok) (fun _ g => g)
  apply h.chain (k:=51)
  exact (screen s r (S:=A) (fun w g => ⟨(ok w g.1).1,g.2.2.1⟩)).map
    fun _ g bad => ⟨g,fun e => bad ⟨g.2,e⟩⟩

/--
id: F6440
from: [I0804, F6195, F6181, F6189, F6439]
keywords: [implicit prefix, payment order, virtual ranges, compatibility]

When the aggregate has an explanation, use the two projection
units before the 77 remaining prefix units and the word tests.
The 51 units already paid for the screen are not charged again.
-/
theorem finish (r : Ready s P)
    (ok : ∀ w, S w → Initial s P w ∧ Seen s p w ∧ usable s.r.b.a p w) :
    Cost (Q E) 2147484599 S (fun w => Back s w ∧ Front s w) := by
  have v (w) (h : S w) : Q4Histogram.Valid (s.r.b.a.v w) :=
    (ok w h).2.1.1.2.2.2.2 (ok w h).2.2
  let B := fun w => S w ∧ state s w
  have a : Cost (Q E) 2 S B := Q4Merge.keep
    (project s (S:=S) (fun w h => ⟨(ok w h).1.2.2.toLinks,v w h⟩)) (fun _ g => g)
  have f : Cost (Q E) 77 B (Q4Implicit.recovered s.pr) := by
    apply Q4Implicit.cost s.pr r.pr
    intro w g
    obtain ⟨⟨_,q,l⟩,⟨_,_,e⟩,_⟩ := ok w g.1
    have u := g.2.2
    rw [l.point,l.state] at u
    exact ⟨q.prefixCheck,e.1,e.2,u⟩
  let C := fun w => B w ∧ Q4Implicit.recovered s.pr w
  have h : Cost (Q E) 2147484520 C (fun w => Q4Words.valid (s.r.b.z w)) := by
    apply Q4Ranges.cost _ _ r.range
    intro w g
    obtain ⟨x,q,l⟩ := (ok w g.1.1).1
    exact ⟨x,l.range.symm.trans g.2.1,q.range⟩
  apply (a.chain (Q4Merge.keep f (fun _ t => t))).chain (k:=2147484520)
  apply h.map
  intro w t bad
  obtain ⟨g,b⟩ := (ok w t.1.1).2.1
  exact ⟨t,fun z => bad ⟨⟨g.1,⟨v w t.1.1,t.1.2⟩,g.2.1⟩,z,t.2.2,b.1⟩⟩

/--
id: F6441
from: [I0804, F6018, F6200, F5876, F6439, F6440]
keywords: [covered lane, aggregate slope, stability conclusion, full integer trace]

Compatibility leads to an integer trace and to a functional
dictionary as a conclusion. The partial facts hold on both branches.
-/
theorem body (r : Ready s P) (d : Fixed s.r.b.a.z p)
    (ok : ∀ w, S w → Initial s P w ∧ Headers s w ∧ Q4Body.residual s w=0) :
    Cost (Q E) 3119056737 S (fun w => Seen s p w ∧ (usable s.r.b.a p w → Done s w)) := by
  let B := fun w => S w ∧ Seen s p w
  let A := fun w => B w ∧ usable s.r.b.a p w
  have h : Cost (Q E) 971572138 S B := Q4Merge.keep
    (seen s p r.toShared d (S:=S) fun w t =>
      ⟨restrict _ (ok w t).1,(ok w t).2.2⟩) (fun _ t => t)
  apply h.chain (k:=2147484599)
  apply (finish s p r (S:=A) fun w t => ⟨(ok w t.1.1).1,t.1.2,t.2⟩).map
  intro w g bad
  obtain ⟨x,u⟩ := Classical.not_imp.mp (show ¬(usable s.r.b.a p w → Done s w)
    from fun v => bad ⟨g.2,v⟩)
  refine ⟨⟨g,x⟩,fun t => u ?_⟩
  have l := (ok w g.1).1.2.2.toLinks
  have proof := checked s w l (ok w g.1).2.1 t.1 t.2
  exact ⟨proof,Q4Semantics.semantic _ _ _ proof,(Q4Raw.bounded l.auth.1 t.2.1).2 _⟩

end
end Akita.Q4Partial
