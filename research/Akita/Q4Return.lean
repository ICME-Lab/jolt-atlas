import Akita.Q4Implicit

/-! I0792. Restore the correct scalar between the two separated
parts of the implicit prefix argument. -/
namespace Akita.Q4Return
open Q4Field Q4Tape Q4Pairing Q4Implicit Q4State Suffix Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {a : Ω → Candidate k}
variable (b : Tape a) (eta later : Ω → E)

def data (w : Ω) := Q4RowFold.terms (a w) (b.d w) (b.r w) (b.c.get w) (p b w) (b.rho.get w)
def prior (w : Ω) :=
  b.old w+Q4Contraction.unpaid (a w) (b.d w) (b.r w)+
  (b.rho.get w*b.y w-b.goal w)+later w-eta w*b.state w+
  ∑ u, Q4RowFold.extra (a w) (b.d w) (b.r w) (b.c.get w) (p b w) (b.rho.get w) u
def restored (w : Ω) := beforeScreen b w+later w-eta w*posted b w

structure Packet (a : Ω → Candidate k) where
  x : Draw Ω Q4RowProbe.Coins
  v : Q4Cubic.Tape Ω

variable (s : Packet a)
def Ready := Q4RowProbe.Setup s.x (data b) s.v
def placed (w : Ω) :=
  Q4RowProbe.Placed s.x (data b) s.v w ∧
  (s.v.a w).z=z (b.c.get w) ∧ (s.v.a w).rho=b.rho.get w ∧
  (s.v.a w).eta=eta w ∧ s.v.old w=prior b eta later w

/--
id: F6182
from: [I0792, F6172, F6179, F6181, E05599]
keywords: [running discrepancy, implicit product, posted first endpoint, independence of later stages]

The initial scalar includes the direction reads still due, the
two prefix terms and the posts outside the cubic sum. The restored
scalar uses the corrected state instead of the raw first report.
-/
theorem recover (w : Ω) (h : placed b eta later s w) :
    Q4RowProbe.offset (data b) s.v w=restored b eta later w := by
  obtain ⟨_,u,v,r,o⟩ := h
  rw [Q4RowProbe.offset,o,u,v,r,prior,add_assoc, data,Q4Stage.contribution,
    add_comm (∑ u, Q4RowFold.extra _ _ _ _ _ _ u)]
  have t := Q4Contraction.sum (a w) (b.d w) (b.r w) (b.c.get w) (p b w)
    (b.rho.get w) (eta w)
  unfold Q4Stage.contribution at t
  rw [t]
  unfold restored beforeScreen base Q4Implicit.residual discrepancy posted Q4Implicit.adjust
  ring

variable [Fintype Ω] {P : Ω → Prop}

/--
id: F6183
from: [I0792, F6149, F6159, F6182]
keywords: [row packet, restored prior, protected scalar, unconditioned loss]

The caller may use any later terms that satisfy the freshness
conditions of the actual cubic packet. The result still contains
both early implicit product obligations.
-/
theorem cost (r : Ready b s) (ok : ∀ w, P w →
    placed b eta later s w ∧ Q4Cubic.passed s.v w) :
    Cost (Q E) 70 P (fun w =>
      restored b eta later w=0 ∧ Q4Bank.checks (a w) (b.d w)) := by
  apply (Q4RowProbe.cost s.x (data b) s.v r (P:=P)
    (fun w h => ⟨(ok w h).1.1,(ok w h).2⟩)).map
  intro w h bad
  exact ⟨h,fun v => bad ⟨(recover b eta later s w (ok w h).1).symm.trans v.1,
    Q4RowFold.headers _ _ (b.r w) (b.c.get w) (p b w) (b.rho.get w) v.2⟩⟩

end
end Akita.Q4Return
