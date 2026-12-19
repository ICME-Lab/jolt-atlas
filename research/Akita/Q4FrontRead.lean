import Akita.Q4FrontFlow

/-! I0821. A first public transcript to all predictions without
assuming a local equation proof, knowledge of scores or a tape. -/
namespace Akita.Q4FrontRead
open Q4Question Q4Program Q4FrontFlow Q4Request Q4Semantics Q4Report
noncomputable section
variable {k n j : ℕ} {W : Type} {b : Book} {w : W}
  {p : Public} {m : Mode n} {d : W → Data k} {f : Forecast W n j} {y : Out n}

/-- Static definitions of the candidate and of the assigned words.
The public lead determines the predicted report and the active rows. -/
structure Assigned (p : Public) (d : Data k) : Prop where
  count : d.source.ones=p.header
  lead : Q4ScoreView.Matches p.screen d.a
  raw : Q4Raw.Linked d.a.x d.source
  qkv : Q4Even.QKV d.a d.source
  twist : Q4Twist.Agrees d.a d.source
  slots : Q4Prior.Placed d.a p.plan d.source
  page : Q4List.Layout d.a d.source

def Return (m : Mode n) (p : Public) (d : Data k) (y : Out n) :=
  Q4Bank.checks d.a p.plan ∧ Q4Twist.Clear d.a ∧ boundary m p d y
def enabled (v : Data k) := Q4Checksums.good v.source ∧ stable v
def Revised (p : Public) (d : Data k) (y : Out 2) :=
  (∀ i, Q4RangeDirect.digit d.source y.range i=0) ∧
  Q4Recover.rebuilt d.source (Q4Raw.ext d.a.x) ∧
  (enabled d → Return changed p d y)

/--
id: F6951
from: [I0821, F5876, F6027, F6061, F6084, F6153, F6200, F6549, F6941, F6947]
keywords: [integer inference, static assignment, restored tables, predictions, strict claim]

Each integer step uses the recovered bounds on the same source.
All tokens follow from the deterministic semantics.
-/
theorem exactTrace {v : Data k} (a : Assigned p v) (plan : Q4Bank.checkedPlan p.plan)
    (g : Return m p v y) (ok : Q4Words.valid v.source) (u : Restored m p v y) :
    Checks v.a.m v.a.r (Q4State.trace v.a) ∧ Q4Joined.Exact v.a := by
  have rot := Q4Twist.all a.raw ok a.twist g.2.1
  have dir := Q4Prior.directions a.raw ok a.slots plan g.1 u.prior
  have score := Q4List.pages _ a.page a.raw ok u.moments u.scores
  have align : Q4State.Aligned v.a (view m p v y) := ⟨rfl,rfl,rfl⟩
  have h := Q4Even.common a.raw ok align u.lookup u.mass a.qkv rot dir score
  exact ⟨h,semantic _ _ _ h⟩

variable {r : Request} {net : Network k} {z : Report r}

/--
id: F6952
from: [I0821, F6389, F6946, F6948, F6951]
keywords: [original segment, stable early labels, exact public report, fixed network]

The original stable case gives the entire expected report.
-/
theorem original {y : Out 4} {f : Forecast W 4 j}
    (u : Gives b w (run legacy p d f) y) (safe : Safe b) (a : Assigned p (d w))
    (id : Q4Public.describes r net (d w).a z) (st : stable (d w))
    (g : Return legacy p (d w) y) : result r net z := by
  obtain ⟨x,h⟩ := Q4FrontFlow.original u safe a.count a.lead st g.2.2
  exact Q4Public.fixed r net _ z id (exactTrace a (path u).plan g x h).2

/--
id: F6953
from: [I0821, F6389, F6917, F6946, F6949, F6951]
keywords: [revised segment, activated dictionary, exact public report, semantic closure]

The changed return condition restores the full report for all
early sources. The active branch is forced by the two count paths.
-/
theorem revised {y : Out 2} {f : Forecast W 2 j}
    (u : Gives b w (run changed p d f) y) (safe : Safe b) (a : Assigned p (d w))
    (id : Q4Public.describes r net (d w).a z)
    (g : Revised p (d w) y) : result r net z := by
  have c := (path u).range
  rw [← a.count] at c
  have on := Q4RangeDirect.activate (s:=fun w => (d w).source) (y:=y.range) (w:=w)
    c safe g.1 g.2.1
  obtain ⟨x,h,st⟩ := Q4FrontFlow.revised u safe a.count a.lead g.1 g.2.1
    (fun q t => (g.2.2 ⟨q,t⟩).2.2)
  exact Q4Public.fixed r net _ z id
    (exactTrace a (path u).plan (g.2.2 ⟨on.1,st⟩) x h).2

end
end Akita.Q4FrontRead
