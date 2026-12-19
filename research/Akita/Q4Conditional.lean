import Akita.Q4Segment

/-! I0808. No challenge predicate needs to choose between
different labels of the same key. The revised protocol uses an
independent affine condition before calling the full reduction. -/
namespace Akita.Q4Conditional
open Q4Field Q4Question Q4Body Q4LastTag Q4FirstCut
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (s : Lane k Ω) (m : Changes Ω) (w : Ω) (b : Book)
def active := Q4First.condition s.r.b w ∧ early s w
def Middle := counts s w ∧ rebuiltAt s w ∧ (active s w → Good s w)

structure Front : Prop where
  range : (Q4First.condition s.r.b w → early s w) →
    Q4AtRange.Revised s.r.b s.range w b (m.start.get w)
  tops : Q4First.equations s.r.b w
  full : active s w → Stage s w b ∧ Q4FirstCut.Wire s w ∧ Q4FirstCut.Layout s w ∧
    s.pr.old w=earlyTotal s m w

/--
id: F6573
from: [I0808, F6316, F6332, F6539, F6551, E05730]
keywords: [inactive branch, arbitrary labels, core, first cut, exact inference]

On a bad count table the receipt test does not read the word
polynomial. On a good table the reconstruction condition already
forces stable labels before the full stage is needed.
-/
theorem front (a : Front s m w b) (safe : Safe b) (g : Middle s w) :
    Verified s w := by
  have y : Q4First.condition s.r.b w → early s w :=
    fun e => (Q4LastTag.stable s w e g.2.1).1
  have t := a.range y
  by_cases c : Q4First.condition s.r.b w
  · have run : active s w := ⟨c,y c⟩
    obtain ⟨r,u,l,h⟩ := a.full run
    exact Q4FirstCut.revised _ _ _ m r t safe u l h a.tops ⟨g.2.2 run,g.1,g.2.1⟩
  exact (c (Q4AtRange.revised _ _ _ _ _ t safe a.tops g.1
    (fun e => (c e).elim)).1).elim

variable {I : Type} [Fintype I] (v : Q4Bill.Lane k Ω I) (z : E)

structure Back : Prop where
  root : Q4AtOpen.Stage v.q w b z
  added : Q4AtOpen.last w b v.b m
  evaluator : Q4Signed.evaluator v.q.trace w
  product : Q4Signed.product v.q.trace w
  rule : Q4SecondCut.Payment v w (mixed v.b m w)
  full : active v.b w → Q4SecondCut.Stage v w b z ∧ Q4SecondCut.Layout v w ∧
    Q4SecondCut.Wire v w ∧ m.old w=Q4Bill.applied v w

/--
id: F6574
from: [I0808, F6560, F6561, F6562, F6573]
keywords: [late segment, independent price, inactive branch, no arbitrary choice]

On the inactive branch the public base linear expression need
not denote any virtual score, word, matrix or direction. Only
the independent extra term and its signed opening are used.
-/
theorem back (h : Back m w b v z) (safe : Safe b) (e : Q4AtOpen.row v.q w z) :
    Middle v.b w := by
  obtain ⟨low,t⟩ := Q4AtOpen.restore _ _ _ h.root safe e h.product h.evaluator
  obtain ⟨u,c,r⟩ := Q4AtOpen.clear _ _ _ _ h.added safe ((h.rule low).symm.trans t)
  refine ⟨c,r,fun g => ?_⟩
  obtain ⟨q,l,f,p⟩ := h.full g
  exact Q4SecondCut.recover _ _ _ _ q safe l f low (p.symm.trans u)

open Q4Payable Q4Linear
omit [Fintype I] in
/--
id: F6575
from: [I0808, F6246, F6363, F6364, F6574]
keywords: [extra coefficient, independent check, arbitrary base bill, unknown trace]

The signed rule on the inactive branch holds for any prior
constant and vector. They must be fixed before the added probe.
The probe's coefficients work for every signed vector.
-/
theorem rule (a : E) (u : Coef) (h : Q4Upgrade.stored v.b w)
    (x : m.old w=due a u (v.b.r.a w).x) :
    ∃ d : E, ∃ f : Coef, (∀ y, Q4Upgrade.added v.b m w y=due d f y) ∧
      (v.q.trace.goal w=a+d → v.q.trace.coef w=u+f →
        Q4Signed.residual v.q.trace w=mixed v.b m w) := by
  obtain ⟨⟨d,f⟩,t,_⟩ := Q4Upgrade.single v.b m w
  refine ⟨d,f,t,fun p q => ?_⟩
  change due (v.q.trace.goal w) (v.q.trace.coef w) (v.b.r.a w).x=_
  rw [Q4Upgrade.split _ _ _ h,x,t,p,q]
  simp only [due,Q4Linear.append]
  ring

end
end Akita.Q4Conditional
