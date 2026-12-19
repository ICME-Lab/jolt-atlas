import Akita.Q4LedgerPay

/-! I0810. Concrete signed messages in place of a payment
assumption. Delay the interpretation of the base register. -/
namespace Akita.Q4PayWire
open Q4Field Q4Question Q4Remit Q4LedgerPay Q4LastTag Q4Signed Q4Upgrade Q4Bill
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {Ω : Type*} {n : ℕ} {I : Type} [Fintype I] (s : Lane n Ω I) (w : Ω)
  (p : Q4ModelSum.Spec I) (d : Changes Ω)
def write (j : Entry) := s.q.trace.goal w=j.1 ∧ s.q.trace.coef w=j.2
def delta := Q4Affine.sample (added s.b d w)
def new := base s w p+delta s w d

omit [Fintype I] in
/--
id: F6687
from: [I0810, F6232, F6343, F6482]
keywords: [signed coefficients, physical scalar, canonical payment]

The projection equation evaluates precisely the selected
constant and coefficient vector at this source.
-/
theorem signed (j : Entry) (a : write s w j) :
    residual s.q.trace w=part (s.b.r.a w).x j := by
  rw [Q4Signed.residual,a.1,a.2]
  rfl

/--
id: F6688
from: [I0810, F6563, F6686, F6687]
keywords: [original payment, rule derived, physical price]

The original signed rule follows from the message assignment
and the low projections. No condition on stable labels enters
this identity.
-/
theorem initial (l : Q4SecondCut.Layout s w) (a : Layout s w p)
    (u : write s w (old s w p))
    (e : s.b.pr.old w=Q4Ranges.residual s.b.r.b s.b.range w) :
    Q4SecondCut.Payment s w (applied s w) :=
  fun h => (signed s w _ u).trans ((forms s w p a l h).1 e)

/--
id: F6689
from: [I0810, F6363, F6364, F6483, F6617, F6687]
keywords: [added probe, unchanged vector, signed payment, inactive branch]

The revised signed equation applies to the base as a raw
functional even when there is no meaningful virtual table.
It does not yet need low authentication.
-/
theorem revised (t : stored s.b w)
    (b : d.old w=part (s.b.r.a w).x (base s w p)) (u : write s w (new s w p d)) :
    residual s.q.trace w=mixed s.b d w := by
  obtain ⟨j,h,_⟩ := single s.b d w
  have f : Q4Payable.Fits (added s.b d w) := ⟨_,_,h⟩
  rw [signed _ _ _ u,new,Q4Charge.plus,delta,(Q4Affine.recover _).2.mp f,
    Q4Upgrade.split _ _ _ t,b]

variable (b : Book) (z : E)
structure Later : Prop where
  root : Q4AtOpen.Stage s.q w b z
  probe : Q4AtOpen.last w b s.b d
  evaluator : Q4Signed.evaluator s.q.trace w
  product : Q4Signed.product s.q.trace w
  countStorage : stored s.b w
  before : d.old w=part (s.b.r.a w).x (base s w p)
  assignment : write s w (new s w p d)
  run : Q4Conditional.active s.b w → Q4SecondCut.Stage s w b z ∧
    Q4SecondCut.Layout s w ∧ Q4SecondCut.Wire s w ∧ Layout s w p ∧
    Q4PriceStart.tagsAt s.b w d

/--
id: F6690
from: [I0810, F6560, F6561, F6562, F6574, F6686, F6689]
keywords: [delayed base, authentic low projections, complete second cut]

Clear the probe before using the full application on a
valid count table. The revised rule now has no implication
from low projections among its premises.
-/
theorem back (r : Later s w p d b z) (safe : Safe b)
    (e : Q4AtOpen.row s.q w z)
    (before : Q4Conditional.active s.b w → s.b.pr.old w=earlyTotal s.b d w) :
    Q4Conditional.Middle s.b w := by
  obtain ⟨h,t⟩ := Q4AtOpen.restore _ _ _ r.root safe e r.product r.evaluator
  have v := revised s w p d r.countStorage r.before r.assignment
  obtain ⟨u,c,g⟩ := Q4AtOpen.clear _ _ _ _ r.probe safe (v.symm.trans t)
  refine ⟨c,g,fun a => ?_⟩
  obtain ⟨q,l,y,j,k⟩ := r.run a
  have x := (forms s w p j l h).2 d k (before a)
  exact Q4SecondCut.recover _ _ _ _ q safe l y h (x.symm.trans (r.before.symm.trans u))

end
end Akita.Q4PayWire
