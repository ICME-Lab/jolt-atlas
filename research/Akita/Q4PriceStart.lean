import Akita.Q4StageExtra

/-! I0810. Retiming the count endpoints leaves exactly two
negative word errors early. Keep the two protocols distinct. -/
namespace Akita.Q4PriceStart
open Q4Field Q4WordBook Q4CountPay Q4WordPlane Q4Remit Q4Charge
open Q4LastTag (Changes earlyTotal)
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} (s : Q4Body.Lane k Ω) (w : Ω)
def words : Entry :=
  (Q4WordBook.goal s w-Q4Region.offset (rates s w),Q4Region.file (rates s w))
def original : Entry := (Q4Remit.goal s w,Q4Remit.file s w)
def tagsAt (m : Changes Ω) :=
  tags s w 2=m.start.get w 0 ∧ tags s w 3=m.start.get w 1

/--
id: F6642
from: [I0810, F6384, F6464, F6330]
keywords: [two word tags, recoded counts, leading endpoints, delayed contribution]

The old count sum is a bookkeeping device. Its two dummy tag
values disappear before any assertion about the recoded leaves.
-/
theorem strip (m : Changes Ω) (o : Q4Forest.ordered s) (a : bitSource s w) (e : tagsAt s w m) :
    earlyTotal s m w=Q4WordBook.goal s w-price (rates s w) (s.r.b.z w) 0 4096 := by
  have h : earlyTotal s m w=Q4CountPay.word s w false+Q4CountPay.word s w true := by
    change (∑ i : Fin 2, m.start.get w i*Q4First.err s.r.b s.range w i)=_
    rw [Fin.sum_univ_two,Q4CountPay.word,Q4CountPay.word]
    simp only [Bool.false_eq_true,if_false,if_true,e.1,e.2]
    rfl
  have r := Q4WordBook.initial s w o a
  rw [Q4CountPay.subtotal s w o a] at r
  rw [h]
  linear_combination r

structure Layout : Prop where
  order : Q4Forest.ordered s
  link : Q4Body.Links s w
  region : Q4Remit.Layout s w

def fixed (p : Entry) :=
  s.pr.old w+Q4Contraction.unpaid (s.r.a w) (s.pr.d w) (s.pr.r w)=
    part (s.r.a w).x p-Q4Remit.head s w-Q4Remit.rem s w-bank s w-Q4Remit.out s w

/--
id: F6643
from: [I0810, F6480, F6642]
keywords: [original charge, signed grids, old counts, first subtotal]

Use the ordinary count contribution in the unmodified calculation.
-/
theorem first (a : Layout s w) (t : s.pr.old w=Q4Ranges.residual s.r.b s.range w) :
    fixed s w (original s w) :=
  Q4Remit.initial s w a.order ⟨a.link,t⟩ a.region

/--
id: F6644
from: [I0810, F6474, F6476, F6479, F6642]
keywords: [revised charge, word intervals, postponed counts, same direction weights]

The revised subtotal uses the same direction compensation and
the same virtual complement. Only the words enter its intercept.
-/
theorem changed (m : Changes Ω) (a : Layout s w) (u : tagsAt s w m)
    (t : s.pr.old w=earlyTotal s m w) : fixed s w (words s w) := by
  rw [fixed,t,strip _ _ _ a.order a.region.raw u,Q4Region.split _ _ a.region.holes,
    Q4Region.paid _ _ _ a.link.auth.1,Q4Wide.unpaid _ _ _ _ a.link.slots,a.region.profile,
    words,part,Q4Payable.due,Q4Remit.head,Q4Remit.rem,bank,Q4Remit.out]
  dsimp only
  ring

variable {I : Type} [Fintype I] (v : Q4Bill.Lane k Ω I)
def rest :=
  Q4Bill.screen v w+Q4Bill.lookup v w+Q4Bill.heads v w+Q4Bill.matrix v w-
    Q4Remit.head v.b w-Q4Remit.rem v.b w-Q4Remit.out v.b w

/--
id: F6645
from: [I0810, F6481, F6641, F6643, F6644]
keywords: [common subtotal, unpaid recognition, original and revised, remaining reads]

The same downstream price applies to both meanings of the
initial register. The signed amount is computed on one array.
-/
theorem split (j : Entry) (h : fixed v.b w j) :
    Q4Bill.applied v w=part (v.b.r.a w).x j+row w v+rest w v := by
  rw [Q4Bill.applied,Q4Return.prior,h,Q4Bill.later,Q4Remit.row,rest]
  ring

end
end Akita.Q4PriceStart
