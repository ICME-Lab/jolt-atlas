import Akita.Q4ColumnPath

/-! I0818. Equality of events in the clean-output law. -/
namespace Akita.Q4ColumnException
open Q4Masks Q4ColumnPath Q4Evidence Q4Application Q4CleanOutput
  Q4Request Q4Semantics Q4System Q4Output
noncomputable section

variable {k n : ℕ} {r : Request} {m : Network k} (c : Slot .head r m)

structure Format (n : ℕ) where
  Ω : Type
  I : Type
  status : Fintype I
  s : Q4Bill.Lane k Ω I
  run : Case c.p → Ω
  masks : Case c.p → Forecast n
  terms : Case c.p → Q4ModelSum.Spec I
  all : ∀ y : Case c.p, matchAt c.p y → Record (masks y) c s (run y) y (terms y)

attribute [instance] Format.status

variable (d : Format c n) (i : c.p.f.Start)
def joint : Full c i → Prop
  | .path y _ => clean c y ∧ matchAt c.p y ∧ ¬correct c.p i ∧
    Facts (d.masks y) d.s (d.run y)
  | _ => False

/--
id: F6861
from: [I0818, F6429, F6589, F6846, F6859, F6860]
keywords: [same trace, exact residual, physical histogram, instability]

The new event with a nonzero weighted discrepancy already
implies instability on the extracted trace itself.
-/
theorem equivalent (o : Full c i) : remaining c i o ↔ joint c d i o := by
  cases o with
  | miss | binding => exact Iff.rfl
  | path y e =>
    constructor
    · rintro ⟨a,_,b,u,t⟩
      exact ⟨a,b,t,required _ _ _ _ _ _ (d.all y b) a u⟩
    rintro ⟨a,b,t,g⟩
    refine ⟨a,rfl,b,?_,t⟩
    intro st
    have u := (d.all y b).rule
    have r : Q4Lookup.stable (d.s.b.r.b.a.v (d.run y)) := by
      unfold Q4Lookup.stable
      rw [u.layout.links.auth.2.1.1]
      change Q4Body.early d.s.b (d.run y)
      rw [Q4Body.early,u.view.id.1,(Q4Instantiate.openAt _ _ _ _ u.view).2]
      exact st
    apply g.discrepancy.weighted
    rw [Q4Delta.gap,Q4Delta.zero _ _ r,mul_zero]

/--
id: F6862
from: [I0818, F6847, F6850, F6861]
keywords: [projected kernel, ordinary mass, simultaneous necessities, same law]

The probability in the original column bound is exactly
the probability of this intersection. No second bad event
or conditional success probability is introduced.
-/
theorem measure (p : Law (Full c i)) :
    unclear c i (project c i p)=p.pr (joint c d i) :=
  (law c i p).2.2.trans (congrArg p.pr (funext fun o => propext (equivalent c d i o)))

end
end Akita.Q4ColumnException
