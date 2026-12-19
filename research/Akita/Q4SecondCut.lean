import Akita.Q4AtOpen

/-! I0807. The row at the beginning of the opening suffix is the
only assertion here obtained from the native argument. -/
namespace Akita.Q4SecondCut
open Q4Field Q4Question Q4Bill
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I]
  (s : Lane k Ω I) (w : Ω) (b : Book) (z : E)

structure Stage : Prop where
  lookup : Q4AtMoments.After w b s.b
  matrix : Q4AtMatrix.Stage s.t w b
  rows : Q4AtRow.Stage w b s.b.pr s.r
  root : Q4AtOpen.Stage s.q w b z

structure Layout : Prop where
  order : s.b.r.b.d=Q4Forest.layout
  links : Q4Body.Links s.b w
  hist : Q4End.hist s w
  model : Q4Low.linked s.t s.q.model s.edits w
  running : prior s w
  rows : Q4Return.placed s.b.pr (eta s) (later s) s.r w
  evaluator : Q4Signed.evaluator s.q.trace w

structure Wire : Prop where
  denom : ∀ j, (s.b.r.b.q w j).2≠0
  heads : s.b.m.m.m.t w=s.b.m.m.m.u w*s.b.m.m.m.v w
  cubic : Q4End.cubic s w
  product : Q4Signed.product s.q.trace w

def Payment (goal : E) :=
  Q4Signed.Low s.q w → Q4Signed.residual s.q.trace w=goal

/--
id: F6562
from: [I0807, F6235, F6236, F6237, F6554, F6556, F6558]
keywords: [second segment, bill, equations, low projections, middle checkpoint]

The same exact residual at the row packet is used in
both protocols. The output is a property of the earlier
prefix and candidate alone.
-/
theorem recover (r : Stage s w b z) (safe : Safe b) (l : Layout s w)
    (u : Wire s w) (v : Q4Signed.Low s.q w) (a : applied s w=0) :
    Q4FirstCut.Good s.b w := by
  have y : Q4Cubic.passed s.r.v w := by
    refine ⟨u.cubic,?_⟩
    rw [Q4Cubic.prior,l.rows.2.2.2.2]
    exact a
  obtain ⟨d,g⟩ := Q4AtRow.restore _ _ _ _ _ _ r.rows safe l.rows y
  have t := Q4AtMatrix.restore _ _ _ r.matrix safe
    ((Q4Bill.restore s w l.links l.running l.model v).symm.trans d)
  exact Q4AtMoments.afterLookup w b s.b r.lookup safe l.order l.links
    u.denom u.heads ((cancel s w l.running).symm.trans t) g

/--
id: F6563
from: [I0807, F6560, F6562]
keywords: [original second segment, scalar row, payment rule, middle test]

From one scalar row, a prefix passing its determined checks
and the original linear payment rule, derive the middle test.
-/
theorem original (r : Stage s w b z) (safe : Safe b) (l : Layout s w)
    (u : Wire s w) (e : Q4AtOpen.row s.q w z) (p : Payment s w (applied s w)) :
    Q4FirstCut.Good s.b w := by
  obtain ⟨low,h⟩ := Q4AtOpen.restore _ _ _ r.root safe e u.product l.evaluator
  exact recover s w b z r safe l u low ((p low).symm.trans h)

/--
id: F6564
from: [I0807, F6560, F6561, F6562]
keywords: [revised second segment, scalar row, late probe, independent digit test]

The changed payment rule discharges the late probe first.
All three extra conclusions refer only to the early source.
-/
theorem revised (m : Q4LastTag.Changes Ω) (r : Stage s w b z)
    (f : Q4AtOpen.last w b s.b m) (safe : Safe b) (l : Layout s w)
    (u : Wire s w) (e : Q4AtOpen.row s.q w z)
    (o : m.old w=applied s w) (p : Payment s w (Q4LastTag.mixed s.b m w)) :
    Q4FirstCut.Full s.b w := by
  obtain ⟨low,h⟩ := Q4AtOpen.restore _ _ _ r.root safe e u.product l.evaluator
  obtain ⟨a,c,d⟩ := Q4AtOpen.clear w b s.b m f safe ((p low).symm.trans h)
  exact ⟨recover s w b z r safe l u low (o.symm.trans a),c,d⟩

end
end Akita.Q4SecondCut
