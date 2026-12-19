import Akita.Q4DigitGrid

/-! I0801. Remove the two deployed count prices from the four
early errors, leaving the two word prices with their actual signs. -/
namespace Akita.Q4CountPay
open Q4Field Q4Raw Q4Low Q4Linear Q4Log Q4Inventory Q4Ranges Q4DigitGrid
  Q4Interval Suffix
open scoped Q4Field
noncomputable section

variable {Ω : Type*} {k : ℕ} (s : Q4Body.Lane k Ω) (w : Ω)

def tags := s.range.x.get w
def lo := (s.range.c false).x w
def hi := (s.range.c true).x w
def poles := s.r.b.r.get w
def scalarPair :=
  scalar (q:=false) (lo s w) (poles s w) (tags s w 0) ((s.range.c false).line w)+
  scalar (q:=true) (hi s w) (poles s w) (tags s w 1) ((s.range.c true).line w)
def file :=
  weights (q:=false) (lo s w) (poles s w) (tags s w 0)+
  weights (q:=true) (hi s w) (poles s w) (tags s w 1)
def prices := scalarPair s w-pay (source (s.r.a w).x) (file s w)
def bitSource := Q4Store.put (s.r.b.z w) (s.r.a w).x=s.r.b.z w
def word (b : Bool) :=
  tags s w (if b then 3 else 2)*(-diff (s.range.u b) (Q4Ranges.words s.r.b) w)

/--
id: F6383
from: [I0801, F6274, F6279, F6382]
keywords: [actual prices, count arrays, terminal projection, tags zero and one]

When both alphabets use the real signed cells and the chronological
index order, the six grids discharge their exact two prices.
-/
theorem bins (o : Q4Forest.ordered s) (h : bitSource s w) :
    prices s w=tags s w 0*diff (s.range.c false) (Q4Ranges.bins s.r.b) w+
      tags s w 1*diff (s.range.c true) (Q4Ranges.bins s.r.b) w := by
  rw [prices,scalarPair,file,Q4Linear.append,add_sub_add_comm,
    terminal (q:=false) _ (s.r.b.z w),terminal (q:=true) _ (s.r.b.z w)]
  unfold bitSource at h
  simp only [Q4DigitGrid.first,h,diff,Q4Ranges.bins,o.2.2.1,Function.comp_def,
    lo,hi,poles]
  rfl

/--
id: F6384
from: [I0801, F6189, F6281, F6383]
keywords: [range subtotal, signed file, two negative word errors, four tags]

The remaining terms have the negative signs corresponding to
the subtraction from the first pole inside gkr.rs.
-/
theorem subtotal (o : Q4Forest.ordered s) (h : bitSource s w) :
    Q4Ranges.residual s.r.b s.range w=prices s w+word s w false+word s w true := by
  rw [bins s w o h]
  change (∑ i : Fin 4, tags s w i*errors s.r.b s.range w i)=_
  rw [Fin.sum_univ_four]
  rfl

end
end Akita.Q4CountPay
