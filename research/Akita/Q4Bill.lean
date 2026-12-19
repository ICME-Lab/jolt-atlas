import Akita.Q4Signed

/-! I0795. Reconstruct contributions from after the implicit product.
A contribution can include terms whose value is still owed by another
component. Only the total is tested. -/
namespace Akita.Q4Bill
open Q4Field Q4Tape Q4State Q4Overlay Q4Signed Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I]
structure Lane (k : ℕ) (Ω : Type*) (I : Type) where
  b : Q4Body.Lane k Ω
  t : Q4Route.Tape Ω I
  r : Q4Return.Packet b.r.a
  q : Queries b.r.a
  edits : Q4Patch.Edits

variable (s : Lane k Ω I)
def eta (w : Ω) := s.b.col.x.get w 6 * (s.b.r.b.a.z.get w)^2
def screen := Q4Merge.folded s.b.v.m (Q4Vote.l s.b.v) (Q4Vote.r s.b.v) (fun _ => 0)
def lookup (w : Ω) :=
  AffineBatch.form (Q4Late.errors s.b.r.b s.b.col w) (s.b.col.x.get w)+
  eta s w*Q4Implicit.posted s.b.pr w
def tags := Q4Merge.folded s.b.m.m.m (Q4Mixed.l s.b.m.m) (Q4Mixed.h s.b.m.m) (fun _ => 0)
def heads (w : Ω) :=
  causal (s.b.r.a w) (s.b.m.v w)+owed (s.b.r.a w) (s.b.m.v w)-
  s.b.m.m.v w 1+fees (s.b.m.x.get w)-Q4Overlay.linear (s.b.r.a w) (s.b.m.v w)+tags s w
def matrix (w : Ω) :=
  Q4Contract.initial (s.t.m w)-s.t.goal w+
    s.t.gamma.get w*(s.t.g w-Q4Low.final s.t s.q.model s.edits w)
def later (w : Ω) := screen s w+lookup s w+heads s w+matrix s w
def applied (w : Ω) :=
  Q4Return.prior s.b.pr (eta s) (later s) w+s.r.v.g w+
    AffineBatch.form (Q4Cubic.errors s.r.v w) (s.r.v.r.get w)
def prior (w : Ω) :=
  s.t.old w=Q4Body.residual s.b w+Q4Contract.initial (s.t.m w)

omit [Fintype I] in
/--
id: F6234
from: [I0795, F6106, F6195, F6182, F6197]
keywords: [running total, column, screen, head charges, left correction]

The subtracted state uses the corrected first operand. Before
adding the matrix, the others reconstruct exactly the scalar
used to start the earlier reduction.
-/
theorem body (w : Ω) (l : Q4Body.Layout s.b w) :
    Q4Implicit.beforeScreen s.b.pr w+(screen s w+lookup s w+heads s w)-
      eta s w*Q4Implicit.posted s.b.pr w=Q4Body.residual s.b w := by
  have q := l.beforeHead
  rw [Q4Moments.earlier,Q4Moments.balance,Q4Late.residual,l.late] at q
  rw [Q4Body.residual,Q4Merge.folded,l.heads.2,Q4Moments.partialSum,← l.screen]
  unfold screen lookup heads tags Q4Merge.folded
  unfold Q4Body.vote Q4Merge.folded at q
  linear_combination -q

/--
id: F6235
from: [I0795, F6228, F6234, F6182, F6215]
keywords: [corrected projections, signed accumulator, return to matrix, posted counterterm]

The actual four weight evaluations suffice to restore the
matrix residual. Both untrusted matrix scalars remain in place.
-/
theorem restore (w : Ω) (l : Q4Body.Layout s.b w) (p : prior s w)
    (m : Q4Low.linked s.t s.q.model s.edits w) (v : Low s.q w) :
    Q4Return.restored s.b.pr (eta s) (later s) w=Q4Route.residual s.t w := by
  rw [Q4Return.restored,later,matrix,Q4Low.terminal _ _ _ _ m v.2,Q4Route.residual,p]
  linear_combination body s w l

/--
id: F6236
from: [I0795, F6234, F6235, F6215]
keywords: [posted matrix, earlier discrepancy, additive bookkeeping]

After the matrix reduction the inserted initial value cancels.
-/
theorem cancel (w : Ω) (p : prior s w) :
    Q4Route.opened s.t w=Q4Body.residual s.b w := by
  rw [Q4Route.opened,p,add_sub_cancel_right]

end
end Akita.Q4Bill
