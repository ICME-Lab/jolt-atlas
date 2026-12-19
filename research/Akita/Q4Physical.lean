import Akita.Q4Forest

/-! I0797. Use the chronological application theorem with complete
forests and the reader's actual terminal evaluation formula. -/
namespace Akita.Q4Physical
open Q4Field Q4Tape Q4Bill Q4End Q4Signed Q4Finish Q4Low Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I] (s : Lane k Ω I)
variable (f : Ω → File)

def charge (w : Ω) :=
  s.q.trace.goal w-Q4Linear.pay (source (s.b.r.a w).x) (coefs (f w))
structure Placed (w : Ω) : Prop where
  b : Q4Body.Layout s.b w
  h : hist s w
  m : linked s.t s.q.model s.edits w
  p : prior s w
  r : Q4Return.placed s.b.pr (eta s) (later s) s.r w
  file : uses (f w) s.q.trace w

structure Checks (w : Ω) : Prop where
  range : Q4Ranges.equations s.b.r.b w
  prefixCheck : Q4Implicit.checked s.b.pr w
  vote : s.b.v.m.t w=s.b.v.m.u w*s.b.v.m.v w
  denom : ∀ j, (s.b.r.b.q w j).2≠0
  heads : s.b.m.m.m.t w=s.b.m.m.m.u w*s.b.m.m.m.v w
  row : cubic s w
  product : Q4Signed.product s.q.trace w

def Input (P : Ω → Prop) (w : Ω) :=
  P w ∧ Checks s w ∧ Placed s f w ∧ Opened s.q w

/--
id: F6280
from: [I0797, F6240, F6265, F6279]
keywords: [physical reduction, placement, guard, actual terminal evaluation]

A remaining source equality concerns only the scalar paid by the
actual signed calls. Neither the evaluation at the final point
nor a full tree multiset is assumed.
-/
theorem reduce {P : Ω → Prop} (o : Q4Forest.ordered s.b) (w : Ω) (a : Input s f P w)
    (paid : Low s.q w → charge s f w=applied s w) : Q4End.Input s P w := by
  obtain ⟨p,c,l,q⟩ := a
  have g := (Q4Forest.guards _ w l.b.toLinks o.1).mpr c.denom
  have b : Q4Body.Wire s.b w := ⟨⟨c.prefixCheck,c.vote,g,c.heads⟩,c.range⟩
  refine ⟨p,⟨b,c.row,c.product⟩,
    ⟨l.b,l.h,l.m,l.p,l.r,evaluation _ _ _ l.file,fun t => ?_⟩,q⟩
  rw [Q4Signed.residual,l.file.2.1]
  exact paid t

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6281
from: [I0778, I0797, F6240, F6280]
keywords: [one full lane, conditional soundness, numerical forests, physical signed evaluation]

Price the nine constructed forests with the physical file of
terminal calls. Keep all pending producer equations explicit.
-/
theorem cost (o : Q4Forest.ordered s.b) (r : Ready s P)
    (ok : ∀ w, S w → Input s f P w)
    (paid : ∀ w, S w → Low s.q w → charge s f w=applied s w) :
    Cost (Q E) 3119056966 S (fun w => Q4Body.early s.b w → Conclusion s w) :=
  Q4End.cost _ r fun w h => reduce s f o w (ok w h) (paid w h)

end
end Akita.Q4Physical
