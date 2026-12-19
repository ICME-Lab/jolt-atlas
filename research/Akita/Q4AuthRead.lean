import Akita.Q4AuthFlow

/-! I0821. Identify mass and polynomial questions on an existing lane. -/
namespace Akita.Q4AuthRead
open Q4Field Q4Question Q4Program Q4AuthFlow
open scoped Q4Field
noncomputable section
variable {k n : ℕ} {Ω : Type*} {W : Type} {b : Book} {w : W} {d : W → Data k}
  {s : Q4Body.Lane k Ω} {t : Ω} {f : Forecast W n} {y : Out}

structure Fields (s : Q4Body.Lane k Ω) (t : Ω) (d : Data k) (y : Out) : Prop where
  candidate : s.r.a t=d.a
  point : s.r.p t=d.p
  state : s.r.s t=d.s
  tag : s.r.q.get t=y.q
  tableAt : s.r.b.a.v t=table d y
  column : s.r.b.a.z.get t=y.z

/--
id: F6945
from: [I0821, F6547, F6853, F6941, F6942]
keywords: [column stage, public fields, conditional recovery, forecast mark]

The stronger forecast mark and both earlier questions hold on
the same path, for any candidate. The authentication equation
is obtained from the actual hidden coefficient.
-/
theorem read (r : Gives b w (run d f) y) (u : Fields s t (d w) y) :
    Q4AtPrefix.mass t b s ∧ Q4AtPrefix.cubic t b s ∧
    Q4Coefficients.Auth (s.r.a t) (s.r.p t) (s.r.q.get t) (s.r.s t) (s.r.b.a.v t) ∧
    (Safe b → ¬(Q4Masks.test (s.r.b.a.v t) (f w y.q y.m)).bad (s.r.b.a.z.get t)) := by
  have h := path r
  refine ⟨?_,?_,?_,?_⟩
  · rw [Q4AtPrefix.mass,u.candidate,u.point,u.state,u.tag]
    exact h.mass
  · rw [Q4AtPrefix.cubic,u.tableAt,u.column]
    exact h.column
  · rw [u.candidate,u.point,u.tag,u.state,u.tableAt]
    exact auth _ _
  rw [u.tableAt,u.column]
  exact h.clean

end
end Akita.Q4AuthRead
