import Akita.Q4LookupPay

/-! I0810. A signed functional computed before the final trace
check. It is applied to the decoded array only in the proof. -/
namespace Akita.Q4LedgerPay
open Q4Field Q4Raw Q4WordBook Q4Remit Q4Affine Q4Charge Q4Bill Q4PriceStart
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {Ω : Type*} {n : ℕ} {I : Type} [Fintype I] (s : Lane n Ω I) (w : Ω)
  (p : Q4ModelSum.Spec I)
def empty (b m : ℕ) := Q4FreePlanes.padding (s.b.r.a w) (s.b.pr.d w) (s.b.r.b.z w) b m
def portion (b m : ℕ) := sample (Q4FreePlanes.sum (s.b.r.a w) (s.b.pr.d w) (rates s.b w) b m)
structure Layout : Prop where
  forest : Q4Forest.ordered s.b
  counts : Q4CountPay.bitSource s.b w
  spare : Q4Region.spare (s.b.r.b.z w)
  ratesAt : s.b.pr.r w=Q4Wide.reads (rates s.b w)
  lane : (s.b.m.v w).lane=Q4Rotate.lane (rates s.b w)
  history : Q4LookupPay.history s w
  matrix : s.t.m w=Q4ModelSum.data p (s.b.r.a w).x
  scalar : empty s w 2840 9
  bank : empty s w 2849 10
  rem : empty s w 2048 432
  out : empty s w 3799 297

/--
id: F6682
from: [I0810, F6636, F6643, F6644]
keywords: [placement, word source, row layout, common initial charge]

These definitions of the virtual trace also suffice for
the four shorter interval prices.
-/
theorem placed (a : Layout s w p) (l : Q4SecondCut.Layout s w) :
    Q4PriceStart.Layout s.b w ∧
    Q4FreePlanes.Layout (s.b.r.a w) (s.b.pr.d w) (s.b.r.b.z w) :=
  ⟨⟨a.forest,l.links,a.counts,a.spare,a.ratesAt⟩,
    l.links.qkv,l.links.rotary,l.links.queries,l.links.slots⟩

/--
id: F6683
from: [I0810, F6629, F6637, F6682]
keywords: [unpaid intervals, empty positions, rotary correction, score-independent]

The obligation of the two large rotary intervals is exactly
the owed amount. The other three prices are scalar linear
functionals, without assuming a range statement.
-/
theorem deduct (a : Layout s w p) (l : Q4SecondCut.Layout s w) :
    Q4Remit.head s.b w=Q4Overlay.owed (s.b.r.a w) (s.b.m.v w)+
      part (s.b.r.a w).x (portion s w 2840 9) ∧
    Q4Remit.rem s.b w=part (s.b.r.a w).x (portion s w 2048 432) ∧
    Q4Remit.out s.b w=part (s.b.r.a w).x (portion s w 3799 297) := by
  have f := (placed s w p a l).2
  refine ⟨?_,Q4FreePlanes.region _ _ _ _ _ _ f a.rem,Q4FreePlanes.region _ _ _ _ _ _ f a.out⟩
  rw [Q4Remit.head,Q4Rotate.cancel _ _ _ _ a.lane f.rot,
    Q4FreePlanes.region _ _ _ _ _ _ f a.scalar]
  rfl

def last : Entry :=
  sample (Q4ScorePay.price w s)+sample (Q4LookupPay.priceAt s w)+
    sample (Q4HeadBalance.retained s w)+sample (Q4ModelSum.amount p s w)-
    portion s w 2840 9-portion s w 2048 432-portion s w 3799 297

/--
id: F6684
from: [I0810, F6350, F6626, F6649, F6657, F6681, F6683]
keywords: [unified payment, output, head, matrix, equality at low projections]

The equality uses the actual sum of the four application
components. Their individual claims need not be true.
-/
theorem terminal (a : Layout s w p) (l : Q4SecondCut.Layout s w) (h : Q4Signed.Low s.q w) :
    Q4PriceStart.rest w s=part (s.b.r.a w).x (last s w p) := by
  have sub (x : Raw) (j k : Entry) : part x (j-k)=part x j-part x k :=
    eq_sub_of_add_eq (by rw [← Q4Charge.plus,sub_add_cancel])
  obtain ⟨u,v,y⟩ := deduct s w p a l
  have b := Q4LookupPay.matchAt s w l.links l.hist h a.history
  rw [Q4PriceStart.rest,u,v,y,Q4ScorePay.matchAt _ _ l.links.queries,
    Q4ModelSum.matchAt _ _ _ a.matrix,Q4HeadBalance.matchAt _ _ l.links.heads]
  simp only [last,sub,Q4Charge.plus]
  linear_combination b

def combine (j : Entry) := j+Q4StageExtra.dueRow s w+last s w p

/--
id: F6685
from: [I0810, F6641, F6645, F6682, F6684]
keywords: [complete signed expression, arbitrary word subtotal, common row charge]

Every term after the chosen initial register has the same
price in both protocols. The ordering of the components
does not require exposing any of the private words.
-/
theorem full (a : Layout s w p) (l : Q4SecondCut.Layout s w) (h : Q4Signed.Low s.q w)
    (j : Entry) (e : fixed s.b w j) :
    part (s.b.r.a w).x (combine s w p j)=applied s w := by
  rw [split _ _ _ e,Q4StageExtra.price _ _ (placed s w p a l).2 a.bank a.ratesAt l.rows,
    terminal s w p a l h,combine,Q4Charge.plus,Q4Charge.plus]

def old := combine s w p (original s.b w)
def base := combine s w p (words s.b w)

/--
id: F6686
from: [I0810, F6643, F6644, F6685]
keywords: [original charge, delayed counts, public functional, low premises]

Use the assigned early register of the respective protocol.
The recoded expression here precedes the final extra probe.
-/
theorem forms (a : Layout s w p) (l : Q4SecondCut.Layout s w) (h : Q4Signed.Low s.q w) :
    (s.b.pr.old w=Q4Ranges.residual s.b.r.b s.b.range w →
      part (s.b.r.a w).x (old s w p)=applied s w) ∧
    ∀ d : Q4LastTag.Changes Ω, tagsAt s.b w d →
      s.b.pr.old w=Q4LastTag.earlyTotal s.b d w →
      part (s.b.r.a w).x (base s w p)=applied s w :=
  ⟨fun e => full s w p a l h _ (first _ _ (placed s w p a l).1 e),
    fun d f e => full s w p a l h _ (changed _ _ d (placed s w p a l).1 f e)⟩

end
end Akita.Q4LedgerPay
