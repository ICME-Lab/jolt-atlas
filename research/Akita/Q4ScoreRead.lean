import Akita.Q4ScoreFlow

/-! I0821. Match a screen computation to the fields on a lane. -/
namespace Akita.Q4ScoreRead
open Q4Field Q4Question Q4Program Q4ScoreView Q4ScoreFlow Q4List Q4State
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {k : ℕ} {Ω : Type*} {W : Type} {b : Book} {w : W} {d : W → Data k}
  {a : Ω → Candidate k} {s : Q4Vote.Tape a} {t : Ω} {v : Public} {y : Out}

structure Fields (s : Q4Vote.Tape a) (t : Ω) (v : Public) (d : Data k) (y : Out) : Prop where
  candidate : a t=d.a
  lead : Matches v d.a
  order : s.u t=v.order
  old : s.old t=d.old
  seed : s.x.get t=y.x.1
  pair : s.r.get t=(y.x.2,y.z)
  cross : s.cross t=y.cross
  product : Q4MergeFlow.Fields (y:=y.product) s.m t

/--
id: F6937
from: [I0821, F6545, F6927, F6932, F6933, F6934]
keywords: [score attachment, public list, cross position, product readout]

Use the actual first vector and pair of scalars. The second
scalar follows the cross. The product and folded value are
the ones used by the prior deterministic cut.
-/
theorem read (r : Gives b w (run v d) y) (f : Fields s t v (d w) y) :
    Q4AtScore.Stage s t b ∧ s.m.t t=s.m.u t*s.m.v t ∧
    Q4Merge.folded s.m (Q4Vote.l s) (Q4Vote.r s) s.old t=value v (d w) y ∧
    Ordered (a t) (s.u t) := by
  have p := path r
  have e := Q4MergeFlow.attach s.m t p.product (Q4Vote.l s) (Q4Vote.r s) (Q4Vote.g s)
    s.old f.product (by simp only [Q4Vote.l,f.candidate,f.pair,operands])
    (by simp only [Q4Vote.r,f.candidate,f.order,f.seed,f.pair,operands])
    (by rw [Q4Vote.g,f.candidate,f.order,f.seed,f.pair,f.cross,claim f.lead]) f.old
  refine ⟨⟨?_,?_,e.1⟩,e.2.1,e.2.2,?_⟩
  · rw [Q4Vote.d,f.candidate,f.order,f.seed,f.pair]
    exact p.block
  · unfold Q4AtScore.afterCross
    simp only [Q4Vote.d,Q4Vote.c,f.candidate,f.order,f.seed,f.pair,f.cross]
    exact p.cross
  rw [f.candidate,f.order]
  exact ordered f.lead p.list

end
end Akita.Q4ScoreRead
