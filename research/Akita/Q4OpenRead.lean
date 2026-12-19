import Akita.Q4OpenFlow

/-! I0822. The public input to the suffix and the old cut. -/
namespace Akita.Q4OpenRead
open Q4Program Q4Question Q4Field Q4OpenView Q4OpenFlow Q4Remit Q4High Q4Low
  Q4Signed Q4RootRow EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {W : Type} {Ω : Type*} {b : Book} {w : W} {p : Start}
  {d : W → Data} {e : Entry} {y : Out} {a : Ω → Q4State.Candidate k}
  {q : Queries a} {t : Ω}

structure Fields (q : Queries a) (t : Ω) (p : Start) (d : Data) (e : Entry)
    (y : Out) : Prop where
  hist : q.hist t=Q4OpenView.hist p d
  model : q.model t=Q4OpenView.model p d
  source : (a t).x=d.x
  goal : q.trace.goal t=e.1
  coef : q.trace.coef t=e.2
  point : q.trace.x t=y.u.1
  last : q.trace.t t=y.u.2
  eval : q.trace.atPoint t=project (vector e.2) y.u.1
  val : q.trace.val t=y.v
  high : q.high.get t=y.high

/--
id: F6960
from: [I0822, F6587, F6955, F6956]
keywords: [evaluation arrays, signed statement, point identity, public opening fields]

On identification of the field values the public points and
the decoded vectors coincide with the two-cut inputs.
-/
theorem statement (f : Fields q t p (d w) e y) :
    submitted q t=points p y ∧ decoded q t=vectors (d w) := by
  rw [submitted,decoded,f.hist,f.model,f.high,f.point,f.val,f.source]
  exact ⟨rfl,rfl⟩

/--
id: F6961
from: [I0822, F6560, F6957, F6960]
keywords: [attached scalar row, product gate, last two tests, coefficient evaluator]

The existing cut obtains its 30 rounds, high draw and final
scalar, including the public evaluator and product check.
-/
theorem read (r : Gives b w (run p d e) y) (f : Fields q t p (d w) e y) :
    Q4AtOpen.Stage q t b y.z ∧ evaluator q.trace t ∧ product q.trace t := by
  have h := path r
  refine ⟨⟨?_,?_,?_⟩,?_,?_⟩
  · simp only [Q4Signed.raw,f.goal,f.coef,f.point,f.last,f.source]
    exact h.trace
  · simp only [Low,f.hist,f.model,f.high]
    exact h.high
  · simp only [Q4AtOpen.batch,Q4AtOpen.histError,Q4AtOpen.traceError,
      Q4AtOpen.modelError,Q4Signed.raw,f.hist,f.model,f.high,f.val,f.source,f.point]
    exact h.batch
  · rw [evaluator,f.eval,f.point,f.coef]
  rw [product,f.last,f.eval,f.val]
  exact h.product

end
end Akita.Q4OpenRead
