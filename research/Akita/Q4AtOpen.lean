import Akita.Q4AtRow

/-! I0807. Last application questions. The opening suffix has a
single scalar row as its statement. -/
namespace Akita.Q4AtOpen
open Q4Field Q4Question Q4LocalTests Q4Low Q4Signed Q4High EntryPrices
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} {a : Ω → Q4State.Candidate k}
  (q : Queries a) (w : Ω) (b : Book)

def traceError := q.trace.val w-project (raw (a:=a) w) (q.trace.x w)
def modelError :=
  let m := q.model w
  let x := (q.high.get w).2
  project m.values x-project (src m) (Fin.append m.low x)
def histError :=
  let h := q.hist w
  let x := (q.high.get w).1
  project h.values x-project (src h) (Fin.append h.low x)

def row (z : E) := histError q w+z*(traceError q w+z*modelError q w)=0
def batch (z : E) := Quad b (histError q w) (traceError q w) (modelError q w) z

structure Stage (z : E) : Prop where
  inner : Q4Rounds.Run b 2
    (fun y => project (vector (q.trace.coef w)) y*project (raw (a:=a) w) y)
    (q.trace.goal w) (q.trace.x w) (q.trace.t w)
  high : Seen b 8 (Q4Signed.Low q w)
    (fun x : Split => openAt (q.hist w) x.1 ∧ openAt (q.model w) x.2) (q.high.get w)
  claims : batch q w b z

/--
id: F6559
from: [I0807, F6220, F6233, F6542]
keywords: [Akita, root row, three scalar openings, single batching question]

Use weights one, z and z squared, in histogram, trace and model
order. One true row on decoded sources restores the three genuine
openings without any smallness premise.
-/
theorem three {z : E} (r : batch q w b z) (safe : Safe b)
    (ok : row q w z) : Opened q w := by
  have t := quad safe r ok
  exact ⟨sub_eq_zero.mp t.1,sub_eq_zero.mp t.2.2,sub_eq_zero.mp t.2.1⟩

/--
id: F6560
from: [I0807, F6222, F6231, F6515, F6559]
keywords: [joint high challenge, 30 signed rounds, raw trace, low vectors]

Use the projected model and histogram and a genuine trace
evaluation to discharge one physical linear equation.
-/
theorem restore {z : E} (r : Stage q w b z) (safe : Safe b)
    (ok : row q w z) (p : product q.trace w) (e : evaluator q.trace w) :
    Q4Signed.Low q w ∧ Q4Signed.residual q.trace w=0 := by
  obtain ⟨h,m,t⟩ := three q w b r.claims safe ok
  refine ⟨safe.read r.high ⟨h,m⟩ (by decide) (joint _ _),sub_eq_zero.mpr ?_⟩
  have g := Q4Rounds.inner safe _ _ r.inner (by
    unfold trueTrace at t
    unfold product at p
    unfold evaluator at e
    rw [p,e,t])
  exact g.trans (Q4Low.dot _ _)

variable (s : Q4Body.Lane k Ω) (u : Q4LastTag.Changes Ω)
def last := Probe b (u.old w) (Q4LastTag.rows s w) (u.finish.get w)

/--
id: F6561
from: [I0807, F6331, F6541]
keywords: [delayed count endpoints, independent reconstruction blocks, late probe]

The revised single joint probe clears both count cells, all
reconstruction obligations and the earlier scalar.
-/
theorem clear (r : last w b s u) (safe : Safe b) (ok : Q4LastTag.mixed s u w=0) :
    Q4LastTag.cleared s u w := by
  have t := probe safe r (by decide) ok
  exact ⟨t.1,Q4LastTag.recover s w t.2⟩

end
end Akita.Q4AtOpen
