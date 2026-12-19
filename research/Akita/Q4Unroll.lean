import Akita.Q4Body

/-! I0793. Remove the head and lookup terms, recover the first
operand, then return to the earlier range check. -/
namespace Akita.Q4Unroll
open Q4Field Q4Tape Q4Body Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ}
variable (s : Lane k Ω)
def Initial (P : Ω → Prop) (w : Ω) := P w ∧ Wire s w ∧ Layout s w
def Common (P : Ω → Prop) (w : Ω) := P w ∧ Later s w ∧ Links s w

def restrict {P : Ω → Prop} {w : Ω} (h : Initial s P w) : Common s P w :=
  ⟨h.1,h.2.1.toLater,h.2.2.toLinks⟩

def Scored (w : Ω) := Q4List.Moments (s.r.a w) ∧ Q4List.Scores (s.r.a w)
def Lines (w : Ω) := Q4Implicit.base s.pr w=0 ∧ Q4Implicit.discrepancy s.pr w=0
def Front (w : Ω) := Q4Words.valid (s.r.b.z w) ∧ Q4Prior.All (s.r.a w) (s.pr.d w) ∧ Scored s w
def Back (w : Ω) := Q4Twist.Clear (s.r.a w) ∧ FromLate s w
def Headers (w : Ω) := Q4Bank.checks (s.r.a w) (s.pr.d w)
def Verified (w : Ω) := Q4Semantics.Checks (s.r.a w).m (s.r.a w).r (Q4State.trace (s.r.a w))

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6197
from: [I0793, F6108, F6196, F5894, F6055]
keywords: [head, lookup, single lane, common prefix, late scalar]

The seven moment tests are recovered on the same histories as the
lookup, with the vote residual and the projected state retained.
-/
theorem back (r : Shared s P) (ok : ∀ w, S w → Common s P w ∧ early s w ∧
    Q4Body.residual s w=0) : Cost (Q E) 971572089 S (Back s) := by
  let B := fun w => S w ∧ Q4Moments.earlier s.m w=0 ∧ Q4Twist.Clear (s.r.a w)
  have h : Cost (Q E) 61 S B := by
    apply Q4Merge.keep (Q4Moments.cost s.m r.heads (P:=S) ?_) (fun _ g => g)
    intro w t
    obtain ⟨⟨_,q,l⟩,_,p⟩ := ok w t
    exact ⟨l.heads,q.heads,p⟩
  have f : Cost (Q E) 971572028 B (FromLate s) := by
    apply late s r
    intro w t
    obtain ⟨⟨p,q,l⟩,u,_⟩ := ok w t.1
    exact ⟨p,q,l,u,l.beforeHead.symm.trans t.2.1⟩
  exact h.chain (f.map fun _ g bad => ⟨g,fun z => bad ⟨g.2.2,z⟩⟩)

/--
id: F6198
from: [I0793, F6075, F6179, F5986]
keywords: [exact screen, residual, previous line, fixed reports]

The first operand itself is unnecessary for these two steps.
Recover the earlier scalar, the right operand, and all score tests.
-/
theorem screen (r : Shared s P) (ok : ∀ w, S w → Common s P w ∧ vote s w=0) :
    Cost (Q E) 51 S (fun w => Scored s w ∧ Lines s w) := by
  have e := Q4Vote.cost s.v r.vote (A:=S) (fun w g => (ok w g).1.2.2.list)
    (fun w g => ⟨(ok w g).1.2.1.vote,(ok w g).2⟩)
  apply (Q4Merge.keep e (fun _ t => t)).chain (k:=1)
  apply (Q4Implicit.separate s.pr r.pr).map
  intro w g bad
  exact ⟨(ok w g.1).1.2.2.screen.symm.trans g.2.1,fun z => bad ⟨g.2.2,z⟩⟩

/--
id: F6199
from: [I0793, F6181, F6189, F6196, F6198, E05600]
keywords: [actual order, implicit product, direction statistics, range membership, before lifting]

With the first operand now in hand the product exposes the
initial signed range discrepancy. Four range leaf equations
are conclusions of the reductions, without a prior membership test.
-/
theorem front (r : Ready s P) (ok : ∀ w, S w → Initial s P w ∧ FromLate s w) :
    Cost (Q E) 2147484648 S (Front s) := by
  let B := fun w => S w ∧ Scored s w ∧ Lines s w
  have g : Cost (Q E) 51 S B := Q4Merge.keep
    (screen s r.toShared (S:=S) fun w t => ⟨restrict s (ok w t).1,(ok w t).2.2⟩) (fun _ t => t)
  have f : Cost (Q E) 77 B (Q4Implicit.recovered s.pr) := by
    apply Q4Implicit.cost s.pr r.pr
    intro w t
    obtain ⟨⟨_,q,l⟩,⟨_,_,u⟩,_⟩ := ok w t.1
    rw [l.point,l.state] at u
    exact ⟨q.prefixCheck,t.2.2.1,t.2.2.2,u⟩
  let C := fun w => B w ∧ Q4Implicit.recovered s.pr w
  have h : Cost (Q E) 2147484520 C (fun w => Q4Words.valid (s.r.b.z w)) := by
    apply Q4Ranges.cost _ _ r.range
    intro w t
    obtain ⟨p,q,l⟩ := (ok w t.1.1).1
    exact ⟨p,l.range.symm.trans t.2.1,q.range⟩
  exact (g.chain (Q4Merge.keep f (fun _ t => t))).chain
    (h.map fun _ t bad => ⟨t,fun z => bad ⟨z,t.2.2,t.1.2.1⟩⟩)

omit [Fintype Ω] in
/--
id: F6200
from: [I0793, F6061, F6084, F6153, F6027, F6197, F6199]
keywords: [full trace, physical direction rows, rotary, verified, common candidate]

At this point every use of shortness is justified by the
recovered range statement, with the same early table everywhere.
-/
theorem checked (w : Ω) (l : Links s w) (a : Headers s w) (b : Back s w)
    (f : Front s w) : Verified s w := by
  obtain ⟨u,h,p,q⟩ := f
  have rot := Q4Twist.all l.auth.1 u l.rotary b.1
  have dir := Q4Prior.directions l.auth.1 u l.slots l.plan a h
  have score := Q4List.pages _ l.queries l.auth.1 u p q
  exact Q4Even.common l.auth.1 u l.auth.2.1 b.2.1.1 b.2.1.2.1 l.qkv rot dir score

/--
id: F6201
from: [I0793, F6197, F6199, F6200, F5876]
keywords: [single lane, conditional implication, integrated trace, all tokens, corrected ordering]

From a successful head terminal accumulator and all direction
headers reach the full common trace. Only the label premise is
left in this conclusion. Layout and packet conditions are explicit
in the inputs. Matrix, opening and row charges enter separately.
-/
theorem cost (r : Ready s P) (ok : ∀ w, S w → Initial s P w ∧ Headers s w ∧
    Q4Body.residual s w=0) :
    Cost (Q E) 3119056737 S (fun w => early s w → Verified s w ∧ Q4Joined.Exact (s.r.a w)) := by
  let A := fun w => S w ∧ early s w
  let B := fun w => A w ∧ Back s w
  have u : Cost (Q E) 971572089 A B := Q4Merge.keep
    (back s r.toShared (S:=A) (fun w t => ⟨restrict s (ok w t.1).1,t.2,(ok w t.1).2.2⟩)) (fun _ t => t)
  have f := front s r (S:=B) (fun w t => ⟨(ok w t.1.1).1,t.2.2⟩)
  apply (u.chain (Q4Merge.keep f (fun _ t => t))).map
  intro w h bad
  by_cases e : early s w
  · refine ⟨⟨h,e⟩,fun t => bad fun _ => ?_⟩
    have v := checked s w (ok w h).1.2.2.toLinks (ok w h).2.1 t.1.2 t.2
    exact ⟨v,Q4Semantics.semantic _ _ _ v⟩
  exact (bad (fun x => (e x).elim)).elim

end
end Akita.Q4Unroll
