import Akita.Q4Bill

/-! I0795. One application lane from the three joint openings to
the causal generation statement. Keep the residual equalities
distinct from the equations actually tested on the wire. -/
namespace Akita.Q4End
open Q4Field Q4Tape Q4Bill Q4Signed Q4Unroll Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I] (s : Lane k Ω I)

structure Ready (P : Ω → Prop) : Prop where
  b : Q4Body.Ready s.b P
  t : Q4Route.Packet s.t
  r : Q4Return.Ready s.b.pr s.r
  q : Packet s.q.trace

def cubic (w : Ω) :=
  s.r.v.t w=Q4Formula.eval (s.r.v.a w).z (s.r.v.a w).rho (s.r.v.a w).eta
    (s.r.v.a w).tags (s.r.v.u w) (Q4Cubic.computed (s.r.v.a w) (s.r.v.x w))
structure Wire (w : Ω) : Prop where
  b : Q4Body.Wire s.b w
  r : cubic s w
  q : product s.q.trace w

def hist (w : Ω) :=
  (s.q.hist w).low=s.b.r.b.a.x w ∧
  s.b.r.b.a.h w=Q4Limbs.lines s.b.r.b.a.e (s.q.hist w)
structure Layout (w : Ω) : Prop where
  b : Q4Body.Layout s.b w
  h : hist s w
  m : Q4Low.linked s.t s.q.model s.edits w
  p : prior s w
  r : Q4Return.placed s.b.pr (eta s) (later s) s.r w
  ev : evaluator s.q.trace w
  tr : Low s.q w → Q4Signed.residual s.q.trace w=applied s w

def Input (P : Ω → Prop) (w : Ω) := P w ∧ Wire s w ∧ Layout s w ∧ Opened s.q w
def Conclusion (w : Ω) := Verified s.b w ∧ Q4Joined.Exact (s.b.r.a w)
def Signed (w : Ω) := Low s.q w ∧ Q4Signed.residual s.q.trace w=0
def Rows (w : Ω) := Q4Route.residual s.t w=0 ∧ Headers s.b w
def Closed (w : Ω) := Q4Body.residual s.b w=0 ∧ Headers s.b w

/--
id: F6237
from: [I0795, F6142, F6182, F6233, F6234]
keywords: [scalar, signed trace, reconstruction, cubic equality, 32 claims]

The checked cubic terminal together with one signed residual
recovers the tagged row equation. No individual claim equality
is assumed here.
-/
theorem cubicCheck (w : Ω) (u : Wire s w) (l : Layout s w) (g : Signed s w) :
    Q4Cubic.passed s.r.v w := by
  refine ⟨u.r,?_⟩
  rw [Q4Cubic.prior,l.r.2.2.2.2]
  exact (l.tr g.1).symm.trans g.2

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6238
from: [I0795, F6183, F6233, F6235, F6237]
keywords: [joint, single continuation, signed terminal, header recovery, restored matrix]

Under the displayed layout obligations the three evaluations
and public checks suffice to expose the matrix residual and
all direction headers except for 138 units.
-/
theorem rows (r : Ready s P) (ok : ∀ w, S w → Input s P w) :
    Cost (Q E) 138 S (Rows s) := by
  have h : Cost (Q E) 68 S (Signed s) := queries s.q r.q fun w g =>
    ⟨(ok w g).2.2.2,(ok w g).2.1.q,(ok w g).2.2.1.ev⟩
  let A := fun w => S w ∧ Signed s w
  have f := Q4Return.cost s.b.pr (eta s) (later s) s.r r.r (P:=A) (by
    intro w g
    obtain ⟨_,u,l,_⟩ := ok w g.1
    exact ⟨l.r,cubicCheck s w u l g.2⟩)
  apply (Q4Merge.keep h (fun _ t => t)).chain (k:=70)
  apply f.map
  intro w g bad
  have l := (ok w g.1).2.2.1
  exact ⟨g,fun t => bad ⟨(restore s w l.b.toLinks l.p l.m g.2.1).symm.trans t.1,t.2⟩⟩

/--
id: F6239
from: [I0795, F6215, F6236, F6238]
keywords: [matrix, recovered headers, full reader, joint query]

The earlier scalar and all headers hold for the same candidate
with an additional 91 units of application error.
-/
theorem close (r : Ready s P) (ok : ∀ w, S w → Input s P w) :
    Cost (Q E) 229 S (Closed s) := by
  apply (Q4Merge.keep (rows s r ok) (fun _ g => g)).chain (k:=91)
  apply (Q4Route.cost s.t r.t).map
  intro w g bad
  exact ⟨g.2.1,fun t => bad ⟨(cancel s w (ok w g.1).2.2.1.p).symm.trans t,g.2.2⟩⟩

/--
id: F6240
from: [I0778, I0795, F5876, F6201, F6239, E05619]
keywords: [joint scalar openings, conditional soundness, Q4Head38, interactive, generation, explicit layout]

This bound is for one ideal application lane with both guarded
responses sampled, before charging native binding or Fiat-Shamir.
The premise of stable early labels is deliberately visible. The
result includes all per-token decisions, not just strict acceptance.
-/
theorem cost (r : Ready s P) (ok : ∀ w, S w → Input s P w) :
    Cost (Q E) 3119056966 S (fun w => Q4Body.early s.b w → Conclusion s w) := by
  apply (Q4Merge.keep (close s r ok) (fun _ g => g)).chain (k:=3119056737)
  apply Q4Unroll.cost s.b r.b
  intro w g
  obtain ⟨v,u,l,_⟩ := ok w g.1
  exact ⟨⟨v,u.b,l.b⟩,g.2.2,g.2.1⟩

end
end Akita.Q4End
