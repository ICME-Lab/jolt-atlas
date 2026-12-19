import Akita.Q4LinearHead

/-! I0810. The residual of the 28-axis head product. -/
namespace Akita.Q4HeadBalance
open Q4Field Q4State Q4ReadPlanes Q4Raw Q4Payable Q4Places Q4Overlay Q4Mixed Finset
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {n : ℕ} (a : Candidate n) (v : Weights) (r : Seed) (z : E)

/--
id: F6654
from: [I0810, F6101, F6619, F6653]
keywords: [causal factors, seven head slots, fixed history]

A key weighted over an inclusive prefix is still an affine
operand, independently of the length of that prefix.
-/
theorem sides (i : Other) :
    Fits (fun x => lhs (vary a x) i) ∧ Fits (fun x => rhs (vary a x) v r i) := by
  cases i with
  | inr i => exact Q4LinearHead.seven a i.1 i.2.1 (v.lane i.1 i.2.1) (tag r i.1 i.2.1) i.2.2
  | inl i =>
    simp only [lhs,rhs,query,Q4Overlay.key,map_intCast]
    exact ⟨(Q4Affine.reads (1162+10*i.1.1.val+i.1.2.val/4) i.2.1.val
      (128*i.1.2.val+i.2.2.val)).2.2.2,
      Q4Payable.total univ _ fun j => ((Q4Affine.reads
        (1162+10*i.1.1.val+(32+(Q4Attention.group i.1.2).val)/4) j.val
        (128*(32+(Q4Attention.group i.1.2).val)+i.2.2.val)).2.2.2.times _).1⟩

def left (x : Raw) := first (data (vary a x) v r) z
def right (x : Raw) := second (data (vary a x) v r) z

/--
id: F6655
from: [I0810, F6618, F6650, F6654]
keywords: [mixed square, head read, scatter, affine operands]

The public gain multiplying the square does not depend on
the raw table. Its placement need not match the other table.
-/
theorem both (j : RowCheck.Row 28) :
    Fits (fun x => left a v r z x j) ∧ Fits (fun x => right a v r z x j) := by
  have mat {U V : Type} [Fintype U] [Fintype V] (e : U → RowCheck.Row 28)
      (d : V → RowCheck.Row 28) (b : Raw → U → E) (c : U → E)
      (l h : Raw → V → E) (hb : ∀ i, Fits (fun x => b x i))
      (hl : ∀ i, Fits (fun x => l x i)) (hh : ∀ i, Fits (fun x => h x i)) :
      Fits (fun x => first (pair e d (b x) c (l x) (h x)) z j) ∧
      Fits (fun x => second (pair e d (b x) c (l x) (h x)) z j) := by
    have yo := Q4Affine.scatter univ e b j hb
    have p := Q4Affine.scatter univ d l j hl
    have q := Q4Affine.scatter univ d h j hh
    exact ⟨yo.plus (p.times z).1,q.plus (((yo.times (Q4Scatter.fill univ e c j)).1.times z).1)⟩
  have e (x : Raw) : gain (vary a x) r=gain a r := by funext i; rfl
  simp only [left,right,data,e]
  exact mat Q4Places.unit other (fun x => originalY (vary a x)) (gain a r)
    (fun x => lhs (vary a x)) (fun x => rhs (vary a x) v r)
    (fun i => (Q4LinearHead.inputs a i.1 i.2.1 i.2.2).2.2.2)
    (fun i => (sides a v r i).1) fun i => (sides a v r i).2

variable {Ω : Type*} {I : Type} [Fintype I] (s : Q4Bill.Lane n Ω I) (w : Ω)
def retained (x : Raw) :=
  let m := s.b.m
  let a := s.b.r.a w
  let r := m.x.get w
  let v := m.v w
  let z := m.m.z.get w
  show E from -(m.m.v w 1)+fees r-linear (vary a x) v+
    Q4ScorePay.endAt m.m.m w (left a v r z) (right a v r z) x

omit [Fintype I] in
/--
id: F6656
from: [I0810, F6646, F6652, F6655]
keywords: [retained head payment, linear offset, posted middle, endpoint charges]

Both final projections and the remaining row constants
can be paid after removing the history and the rotary bill.
-/
theorem affine : Fits (retained s w) := by
  let m := s.b.m
  let a := s.b.r.a w
  let v := m.v w
  have l : Fits (fun x => linear (vary a x) v) :=
    Q4Payable.total univ _ fun g => Q4Payable.total univ _ fun t =>
      (Q4LinearHead.aggregate a g t (v.lane g t)).2
  have e := both a v (m.x.get w) (m.m.z.get w)
  exact ((basic.1 (-(m.m.v w 1)+fees (m.x.get w))).minus l).plus
    (Q4ScorePay.endPrice m.m.m w (left a v (m.x.get w) (m.m.z.get w))
      (right a v (m.x.get w) (m.m.z.get w)) (fun j => (e j).1) fun j => (e j).2)

omit [Fintype I] in
/--
id: F6657
from: [I0810, F6105, F6617, F6656]
keywords: [causal balance, rotary balance, head scalar, correction terms]

No validity claim about a score is used. The exact two
nonlinear amounts appear at their original signs.
-/
theorem matchAt (e : Q4Moments.layout s.b.m w) :
    Q4Bill.heads s w=causal (s.b.r.a w) (s.b.m.v w)+owed (s.b.r.a w) (s.b.m.v w)+
      Q4Remit.part (s.b.r.a w).x (Q4Affine.sample (retained s w)) := by
  rw [(Q4Affine.recover _).2.mp (affine s w)]
  simp only [Q4Bill.heads,Q4Bill.tags,Q4Merge.folded,Q4Mixed.l,Q4Mixed.h,e.1,
    retained,Q4ScorePay.endAt,left,right]
  unfold vary
  ring

end
end Akita.Q4HeadBalance
