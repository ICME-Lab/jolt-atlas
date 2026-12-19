import Akita.Q4LastTag

/-! I0799. Return through the unchanged application exactly on the
good count branch. The range-specific endpoint is left separate. -/
namespace Akita.Q4Interim
open Q4Field Q4Body Q4Tape Q4Unroll Q4LastTag Q4First Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (s : Lane k Ω) (m : Changes Ω)

def Result (w : Ω) :=
  Back s w ∧ Scored s w ∧ Q4Implicit.recovered s.pr w
def IfGood (w : Ω) := condition s.r.b w → Result s w
def Input (P : Ω → Prop) (w : Ω) :=
  Common s P w ∧ rebuiltAt s w ∧ counts s w ∧ Q4Body.residual s w=0 ∧
    s.pr.old w=earlyTotal s m w ∧ Q4First.equations s.r.b w ∧ Headers s w

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6335
from: [I0799, F6181, F6198, F6199, E05653]
keywords: [common prefix, screen, state, before range, shared application]

Recover the old charge, score conditions and all three direction
statistics without assuming which initial range formula was used.
-/
theorem recover (r : Shared s P) (ok : ∀ w, S w → Common s P w ∧ FromLate s w) :
    Cost (Q E) 128 S (fun w => Scored s w ∧ Q4Implicit.recovered s.pr w) := by
  let B := fun w => S w ∧ Scored s w ∧ Lines s w
  have g : Cost (Q E) 51 S B := Q4Merge.keep
    (screen s r (S:=S) fun w t => ⟨(ok w t).1,(ok w t).2.2⟩) (fun _ t => t)
  have f : Cost (Q E) 77 B (Q4Implicit.recovered s.pr) := by
    apply Q4Implicit.cost s.pr r.pr
    intro w t
    obtain ⟨⟨_,q,l⟩,⟨_,_,u⟩,_⟩ := ok w t.1
    rw [l.point,l.state] at u
    exact ⟨q.prefixCheck,t.2.2.1,t.2.2.2,u⟩
  exact g.chain (f.map fun _ h n => ⟨h,fun z => n ⟨h.2.1,z⟩⟩)

/--
id: F6336
from: [I0799, F6197, F6332, F6335]
keywords: [adaptive tape, implication, true counts, label prerequisite, common screen]

On correctly encoded digits the independent linear tests supply
the early premise. The other branch imposes no restriction here.
-/
theorem middle (r : Shared s P) (ok : ∀ w, S w → Input s m P w) :
    Cost (Q E) 971572217 S (IfGood s) := by
  let A := fun w => S w ∧ condition s.r.b w
  let B := fun w => A w ∧ Back s w
  have t : Cost (Q E) 971572089 A B := by
    apply Q4Merge.keep (back s r (S:=A) ?_) (fun _ h => h)
    intro w h
    obtain ⟨g,e,_,z,_⟩ := ok w h.1
    exact ⟨g,(Q4LastTag.stable s w h.2 e).1,z⟩
  have g := recover s r (S:=B) fun w h => ⟨(ok w h.1.1).1,h.2.2⟩
  apply (t.chain (Q4Merge.keep g (fun _ h => h))).map
  intro w h bad
  by_cases c : condition s.r.b w
  · exact ⟨⟨h,c⟩,fun z => bad fun _ => ⟨z.1.2,z.2⟩⟩
  exact (bad fun q => (c q).elim).elim

/--
id: F6337
from: [I0799, F6329, F6334, F6336]
keywords: [recovered count source, conditional words, chronological roots, full histogram]

Use the original tape for the four-root selection and the early
guard. The word endpoint remains conditional until the actual
count equations have been priced.
-/
theorem histogram (r : Q4First.Ready s.r.b s.range P) (f : Q4LastTag.Ready s m)
    (ok : ∀ w, S w → Input s m P w ∧ IfGood s w) :
    Cost (Q E) 2147484520 S (fun w => Q4OneDraw.exactCounts (s.r.b.z w)) := by
  have e := Q4LastTag.words s m f (P:=S) (by
    intro w h a
    obtain ⟨⟨_,_,_,_,u,_⟩,v⟩ := ok w h
    exact u.symm.trans (v a).2.2.1)
  apply (Q4Merge.keep e (fun _ h => h)).chain (k:=2147484519)
  apply Q4First.cost _ _ r
  intro w h
  obtain ⟨⟨p,_⟩,_,a,_,_,b,_⟩ := (ok w h.1).1
  exact ⟨p,⟨a,h.2⟩,b⟩

omit [Fintype Ω] in
/--
id: F6338
from: [I0799, F5876, F6200, F6304, F6332, F6337]
keywords: [verified common trace, inference, all positions, authenticated inputs]

The recovered count property activates the implication and
certifies the typed high keys. The resulting whole-word assertion
then justifies every previous modular-to-integer lift.
-/
theorem complete (w : Ω) (u : Input s m P w) (v : IfGood s w)
    (e : Q4OneDraw.exactCounts (s.r.b.z w)) :
    Verified s w ∧ Q4Joined.Exact (s.r.a w) := by
  obtain ⟨⟨_,_,l⟩,h,_,_,_,_,a⟩ := u
  obtain ⟨b,p,_,q⟩ := v e.1
  have typed := (Q4LastTag.stable s w e.1 h).2
  have c := checked s w l a b ⟨Q4Recode.decode _ typed e.2,q,p⟩
  exact ⟨c,Q4Semantics.semantic _ _ _ c⟩

/--
id: F6339
from: [I0799, F6201, F6336, F6337, F6338]
keywords: [full application, independent membership, same subtotal, conditional composition]

The same part of the reduction as in F6201 now has an unconditional
conclusion at the same cost. Both delayed count tests and the 33
linear tests must still be supplied at this boundary.
-/
theorem cost (r : Shared s P) (a : Q4First.Ready s.r.b s.range P)
    (f : Q4LastTag.Ready s m) (ok : ∀ w, S w → Input s m P w) :
    Cost (Q E) 3119056737 S (fun w => Verified s w ∧ Q4Joined.Exact (s.r.a w)) := by
  let T := fun w => S w ∧ IfGood s w
  have u : Cost (Q E) 971572217 S T := Q4Merge.keep (middle s m r ok) (fun _ h => h)
  have q := histogram s m a f (S:=T) fun w h => ⟨ok w h.1,h.2⟩
  exact u.chain (q.map fun w h n => ⟨h,fun e => n (complete s m w (ok w h.1) h.2 e)⟩)

end
end Akita.Q4Interim
