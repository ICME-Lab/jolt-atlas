import Akita.Q4PrefixFlow

/-! I0821. Identify the chronological fields of the implicit product. -/
namespace Akita.Q4PrefixRead
open Q4Field Q4Question Q4Program Q4PrefixFlow Q4State
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {W : Type} {b : Book} {w : W} {d : W → Data k}
  {a : Ω → Candidate k} {p : Q4Implicit.Tape a} {t : Ω} {y : Out}

structure Fields (p : Q4Implicit.Tape a) (t : Ω) (d : Data k) (y : Out) : Prop where
  candidate : a t=d.a
  plan : p.d t=d.plan
  rates : p.r t=d.rates
  old : p.old t=d.old
  seed : p.c.get t=y.c
  goal : p.goal t=y.g
  point : p.x t=y.packet.1
  last : p.t t=y.packet.2
  state : p.state t=y.report.1
  right : p.y t=y.report.2
  tag : p.rho.get t=y.tag

/--
id: F6931
from: [I0821, F6546, F6928]
keywords: [implicit prefix fields, old residual, adjusted left factor, direction seed]

Both boundary values and all chronological questions agree under
pointwise identification of the input data and returned fields.
-/
theorem read (r : Gives b w (run d) y) (f : Fields p t (d w) y) :
    Q4AtPrefix.Packet p t b ∧ Q4Implicit.checked p t ∧
    Q4Implicit.beforeScreen p t=value (d w) y ∧ Q4Implicit.posted p t=state (d w) y ∧
    Q4Implicit.p p t=Q4Index.probe y.packet.1 := by
  have h := path r
  have first : Q4Implicit.base p t=base (d w) y.c y.g := by
    rw [Q4Implicit.base,Q4Implicit.residual,f.old,f.candidate,f.plan,f.rates,f.seed,f.goal]
    rfl
  have second : Q4Implicit.discrepancy p t=deltaR (d w) y.c y.packet.1 y.report.2 := by
    rw [Q4Implicit.discrepancy,Q4Implicit.p,f.right,f.candidate,f.plan,f.rates,f.seed,f.point]
    rfl
  refine ⟨⟨?_,?_,?_⟩,?_,?_,?_,?_⟩
  · rw [Q4Implicit.recovered,f.old,f.candidate,f.plan,f.seed]
    exact h.seed
  · simp only [Q4Implicit.L,Q4Implicit.R,f.candidate,f.plan,f.seed,f.rates,f.goal,f.point,f.last]
    exact h.packet
  · rw [first,second,f.tag]
    exact h.tag
  · rw [Q4Implicit.checked,f.last,f.state,f.right]
    exact h.product
  · rw [Q4Implicit.beforeScreen,first,second,f.tag]
    rfl
  · rw [Q4Implicit.posted,Q4Implicit.adjust,Q4Implicit.p,f.state,f.candidate,f.plan,f.seed,f.point]
    rfl
  rw [Q4Implicit.p,f.point]

end
end Akita.Q4PrefixRead
