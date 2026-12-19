import Akita.Q4Wide
import Akita.Q4Envelope

/-! I0805. Remove ranges.rs from the scalar charge. Retain
the signs and terms still owed by each later reader. -/
namespace Akita.Q4Remit
open Q4Field Q4WordBook Q4Bill Q4Linear Q4Low Q4Payable
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I]
variable (s : Q4Body.Lane k Ω) (w : Ω)

structure Layout : Prop where
  raw : Q4CountPay.bitSource s w
  holes : Q4Region.spare (s.r.b.z w)
  profile : s.pr.r w=Q4Wide.reads (rates s w)

def goal := Q4CountPay.scalarPair s w+Q4WordBook.goal s w-Q4Region.offset (rates s w)
def file := Q4CountPay.file s w+Q4Region.file (rates s w)
def start := due (goal s w) (file s w) (s.r.a w).x
def head := Q4Region.heads (rates s w) (s.r.b.z w)
def rem := Q4Region.rem (rates s w) (s.r.b.z w)
def bank := Q4Region.bank (rates s w) (s.r.b.z w)
def out := Q4Region.output (rates s w) (s.r.b.z w)

/--
id: F6480
from: [I0805, F6383, F6464, F6474, F6476, F6479]
keywords: [signed price, count grids, direct grids, gate rank, prefix debit]

The unpaid term in the scalar prior cancels both weighted
direction intervals. The direct intercept has the grid and
rank biases subtracted, including the complement constant.
-/
theorem initial (o : Q4Forest.ordered s) (a : Q4Body.Layout s w) (l : Layout s w) :
    s.pr.old w+Q4Contraction.unpaid (s.r.a w) (s.pr.d w) (s.pr.r w)=
      start s w-head s w-rem s w-bank s w-out s w := by
  rw [a.range,Q4WordBook.initial s w o l.raw,Q4Region.split _ _ l.holes,
    Q4Region.paid _ _ _ a.auth.1,Q4Wide.unpaid _ _ _ _ a.slots,l.profile,
    start,due,goal,file,Q4Linear.append,Q4CountPay.prices,head,rem,bank,out]
  ring

variable (v : Q4Bill.Lane k Ω I)
def row :=
  (v.b.pr.rho.get w*v.b.pr.y w-v.b.pr.goal w)-eta v w*v.b.pr.state w+
    (∑ u, Q4RowFold.extra (v.b.r.a w) (v.b.pr.d w) (v.b.pr.r w) (v.b.pr.c.get w)
      (Q4Implicit.p v.b.pr w) (v.b.pr.rho.get w) u)-bank v.b w+v.r.v.g w+
    AffineBatch.form (Q4Cubic.errors v.r.v w) (v.r.v.r.get w)
def other :=
  screen v w+lookup v w+heads v w+matrix v w-head v.b w-rem v.b w-out v.b w

/--
id: F6481
from: [I0805, F6182, F6234, F6235, F6480]
keywords: [remaining scalar, matrix, direction rows, original reader, required sum]

Only two further combinations are due. The bank shares the row
correction. The other three residual intervals remain attached
to the combined screen, lookup, heads and matrix computation.
-/
theorem subtotal (o : Q4Forest.ordered v.b) (a : Q4Body.Layout v.b w) (l : Layout v.b w) :
    applied v w=start v.b w+row w v+other w v := by
  rw [applied,Q4Return.prior,initial v.b w o a l,later,row,other]
  ring

abbrev Entry := E × Coef
def part (x : Q4Raw.Raw) (u : Entry) := due u.1 u.2 x
def merged (f : Ω → Q4Finish.File) (a b : Entry) :=
  v.q.trace.goal w=goal v.b w+a.1+b.1 ∧
  Q4Finish.coefs (f w)=file v.b w+a.2+b.2

/--
id: F6482
from: [I0778, I0805, F6246, F6280, F6481]
keywords: [physical terminal, merge calls, signed trace, producer equations]

Two remaining producer identities and an additive accounting
of their actual calls suffice for the full signed charge.
-/
theorem paid (f : Ω → Q4Finish.File) (o : Q4Forest.ordered v.b)
    (a : Q4Body.Layout v.b w) (l : Layout v.b w) (p q : Entry) (g : merged w v f p q)
    (h : row w v=part (v.b.r.a w).x p) (t : other w v=part (v.b.r.a w).x q) :
    Q4Physical.charge v f w=applied v w := by
  rw [Q4Physical.charge,g.1,g.2,Q4Linear.append,Q4Linear.append,subtotal w v o a l,h,t]
  unfold start part due
  ring

end
end Akita.Q4Remit
