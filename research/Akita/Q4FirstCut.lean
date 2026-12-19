import Akita.Q4AtPrefix

/-! I0807. Everything in the first implication is determined by
the first candidate and the public history up to the second cut. -/
namespace Akita.Q4FirstCut
open Q4Field Q4Question Q4Body Q4Unroll Q4AtPrefix Q4Even
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (s : Lane k Ω) (w : Ω) (b : Book)

structure Layout : Prop where
  auth : Q4Joined.Layout s.r w
  qkv : QKV (s.r.a w) (s.r.b.z w)
  rotary : Q4Twist.Agrees (s.r.a w) (s.r.b.z w)
  slots : Q4Prior.Placed (s.r.a w) (s.pr.d w) (s.r.b.z w)
  plan : Q4Bank.checkedPlan (s.pr.d w)
  list : Q4List.Ordered (s.r.a w) (s.v.u w)
  queries : Q4List.Layout (s.r.a w) (s.r.b.z w)
  screen : s.v.old w=Q4Implicit.beforeScreen s.pr w
  point : s.r.p w=Q4Implicit.p s.pr w
  state : s.r.s w=Q4Implicit.posted s.pr w

def restrict (l : Links s w) : Layout s w :=
  ⟨l.auth,l.qkv,l.rotary,l.slots,l.plan,l.list,l.queries,l.screen,l.point,l.state⟩

structure Wire : Prop where
  prefixCheck : Q4Implicit.checked s.pr w
  vote : s.v.m.t w=s.v.m.u w*s.v.m.v w

structure Stage : Prop where
  prefixCheck : Q4AtPrefix.Packet s.pr w b
  score : Q4AtScore.Stage s.v w b
  mass : Q4AtPrefix.mass w b s
  lookup : Q4AtPrefix.cubic w b s

structure Good : Prop where
  headers : Headers s w
  rotary : Q4Twist.Clear (s.r.a w)
  score : vote s w=0
  lookup : boundary w s

structure Full : Prop extends Good s w where
  counts : Q4LastTag.counts s w
  rebuilt : Q4LastTag.rebuiltAt s w

def Result := Back s w ∧ Scored s w ∧ Q4Implicit.recovered s.pr w
def Verified := Q4Unroll.Verified s w ∧ Q4Joined.Exact (s.r.a w)

/--
id: F6548
from: [I0807, F6545, F6546, F6547]
keywords: [early implication, no histogram, label stability, first segment]

On the stable branch restore the exact mass, score and
direction data and the scalar entering the prefix.
-/
theorem middle (r : Stage s w b) (safe : Safe b) (u : Wire s w)
    (l : Layout s w) (g : Good s w) (e : early s w) : Result s w := by
  have f := Q4AtPrefix.read w b s r.mass r.lookup safe l.auth g.lookup e
  obtain ⟨z,t⟩ := Q4AtScore.restore s.v w b r.score safe l.list ⟨u.vote,g.score⟩
  have x := f.2.2
  rw [l.point,l.state] at x
  exact ⟨⟨g.rotary,f,g.score⟩,t,Q4AtPrefix.restore s.pr w b r.prefixCheck
    safe u.prefixCheck x (l.screen.symm.trans z)⟩

/--
id: F6549
from: [I0807, F5876, F6027, F6061, F6084, F6153, F6200, F6548]
keywords: [integer semantics, checked rows, all predictions, prefix layout]

The deterministic inference implication uses only the early
part of the layout. The range property is used to lift every
modular equality to the registered integer semantics.
-/
theorem finish (l : Layout s w) (g : Good s w) (p : Result s w)
    (u : Q4Words.valid (s.r.b.z w)) : Verified s w := by
  obtain ⟨t,a,_,h⟩ := p
  have rot := Q4Twist.all l.auth.1 u l.rotary t.1
  have dir := Q4Prior.directions l.auth.1 u l.slots l.plan g.headers h
  have score := Q4List.pages _ l.queries l.auth.1 u a.1 a.2
  have ok := Q4Even.common l.auth.1 u l.auth.2.1 t.2.1.1 t.2.1.2.1 l.qkv rot dir score
  exact ⟨ok,Q4Semantics.semantic _ _ _ ok⟩

/--
id: F6550
from: [I0807, F6538, F6548, F6549]
keywords: [original first segment, conditional inference, early dictionary]

The original first segment still needs an independent stability
premise about the committed trace. An accepted opening alone
does not provide that premise in this proof.
-/
theorem original (r : Stage s w b) (a : Q4AtRange.Original s.r.b s.range w b)
    (safe : Safe b) (u : Wire s w) (l : Layout s w)
    (q : s.pr.old w=Q4Ranges.residual s.r.b s.range w)
    (d : Q4Ranges.equations s.r.b w) (g : Good s w) :
    early s w → Verified s w := by
  intro e
  have v := middle s w b r safe u l g e
  exact finish s w l g v (Q4AtRange.original _ _ _ _ a safe d (q.symm.trans v.2.2.1))

/--
id: F6551
from: [I0807, F6304, F6332, F6338, F6539, F6548, F6549]
keywords: [revised first segment, exact inference, arbitrary signed vector, no gate premise]

The implication on the good branch discharges the conditional
word obligation. Genuine count endpoints force this branch.
No early label consistency is assumed.
-/
theorem revised (m : Q4LastTag.Changes Ω) (r : Stage s w b)
    (a : Q4AtRange.Revised s.r.b s.range w b (m.start.get w))
    (safe : Safe b) (u : Wire s w) (l : Layout s w)
    (q : s.pr.old w=Q4LastTag.earlyTotal s m w)
    (d : Q4First.equations s.r.b w) (g : Full s w) : Verified s w := by
  have v (e : Q4First.condition s.r.b w) :=
    middle s w b r safe u l g.toGood (Q4LastTag.stable s w e g.rebuilt).1
  have t := Q4AtRange.revised _ _ _ _ _ a safe d g.counts
    (fun e => q.symm.trans (v e).2.2.1)
  have y := (Q4LastTag.stable s w t.1 g.rebuilt).2
  exact finish s w l g.toGood (v t.1) (Q4Recode.decode _ y t.2)

end
end Akita.Q4FirstCut
