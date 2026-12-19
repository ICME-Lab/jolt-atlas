import Akita.Q4Affine

/-! I0810. At fixed messages and a fixed public model, one factor
of every active product is independent of the raw trace. -/
namespace Akita.Q4ModelSum
open Q4Field Q4Matrix Q4Payable Q4Remit Q4Contract Q4Raw
  Suffix EntryPrices RowCheck Finset
open scoped Q4Field
noncomputable section

structure Spec (I : Type) where
  mat : Q4Matrix.Matrix
  sel : I → Q4Matrix.Lane → E
  lin : I → Col → Entry
  beta : Index → Q4Matrix.Lane → E
  up : Index → Col → Entry
  out : Index → Col → E
  val : Index → Q4Matrix.Lane → Entry

variable {I : Type} (p : Spec I)
def data (x : Raw) : Data I where
  mat := p.mat
  sel := p.sel
  lin i c := part x (p.lin i c)
  beta := p.beta
  up i c := part x (p.up i c)
  out := p.out
  val i j := part x (p.val i j)

def read (u : Entry) : Fits (fun x => part x u) := ⟨_,_,fun _ => rfl⟩

/--
id: F6621
from: [I0810, F6206, F6346, F6348, F6617]
keywords: [model contraction, affine right operand, signed heights, fixed weights]

All registered matrix entries and all four correction segments
may be fixed to arbitrary values. Each dot product is affine.
-/
theorem column (a : Col → Entry) (r : Q4Matrix.Lane) :
    Fits (fun x => dot p.mat (fun i => part x (a i)) r) :=
  Q4Payable.total univ _ fun i => ((read (a i)).times _).1

variable [Fintype I]
/--
id: F6622
from: [I0810, F6206, F6345, F6346, F6348, F6621]
keywords: [up, down, value, output, active product, signed table]

The Down and Output contractions may use arbitrary public
selectors. The Up or Value operand may use the signed table.
-/
theorem start : Fits (fun x => initial (data p x)) := by
  refine Q4Payable.total univ (fun x => rowSum (data p x)) fun r => ?_
  simp only [rowSum,data]
  apply Fits.plus
  · exact Q4Payable.total univ _ fun i => ((column p (p.lin i) r).times _).1
  exact Q4Payable.total univ _ fun i =>
    ((((column p (p.up i) r).times _).1.plus (read (p.val i r))).times _).2

variable (r : RowPt) (u : ActPt) (d l : E)
/--
id: F6623
from: [I0810, F6207, F6215, F6346, F6348, F6621]
keywords: [terminal column, posted factor, beta, physical weight, affine coefficient]

This holds without substituting the posted left or right limits
by their true values. It is thus available before matrix recovery.
-/
theorem projected (i : Col) :
    Fits (fun x => coeff (data p x) r u d l i) := by
  simp only [coeff,linCol,data]
  apply Fits.plus
  · exact ((Q4Payable.total univ _ fun j => ((read (p.lin j i)).times _).1).times _).1
  exact Q4Payable.total univ _ fun j =>
    ((((read (p.up j i)).times _).1.plus (basic.1 _)).times _).1

def last (y : ColPt) (a : Seg → E) (x : Raw) :=
  (∑ i, a i*project (fun j => coeff (data p x) r u d l (i,j)) y)+
    Q4Carry.theta y*(d*directSum (data p x) r u)

variable (y : ColPt) (a : Seg → E)
/--
id: F6624
from: [I0810, F6228, F6349, F6623]
keywords: [direct value, segment, low claims, arbitrary transmitted weights]

Each of the four segment scalars is fixed at the public low
claim. The direct Value term survives both projections.
-/
theorem finish : Fits (last p r u d l y a) := by
  unfold last
  apply Fits.plus
  · exact Q4Payable.total univ _ fun i => ((probe _ y
      (fun j => projected p r u d l (i,j))).times _).1
  have t : Fits (fun x => directSum (data p x) r u) :=
    probe _ u fun j => probe _ r fun i => read (p.val j i)
  exact ((((t.times d).1).times _).1)

def bill (goal g gamma : E) (x : Raw) :=
  initial (data p x)-goal+gamma*(g-last p r u d l y a x)

/--
id: F6625
from: [I0810, F6235, F6347, F6622, F6624]
keywords: [fixed public endpoints, matrix payment, public model, signed trace]

Compute a public functional for the matrix part of the bill.
Its calibration depends only on the public spec and the packet.
-/
theorem affine (goal g gamma : E) : Fits (bill p r u d l y a goal g gamma) :=
  ((start p).minus (basic.1 _)).plus
    (((basic.1 g).minus (finish p r u d l y a)).times gamma).1

variable {Ω : Type*} {k : ℕ} (s : Q4Bill.Lane k Ω I) (w : Ω)
def amount := bill p (s.t.x w) (s.t.u w) (s.t.d w) (s.t.l.get w) (s.t.y w)
  (Q4Low.corrected (s.q.model w) s.edits (s.t.x w) (s.t.y w))
  (s.t.goal w) (s.t.g w) (s.t.gamma.get w)

/--
id: F6626
from: [I0810, F6234, F6235, F6617, F6625]
keywords: [matrix source specification, actual scalar, signed coefficient]

Use only the input placement. Correctness of the announced
column values is handled later by the opening reduction.
-/
theorem matchAt (e : s.t.m w=data p (s.b.r.a w).x) :
    Q4Bill.matrix s w=part (s.b.r.a w).x (Q4Affine.sample (amount p s w)) := by
  have h : Fits (amount p s w) := affine _ _ _ _ _ _ _ _ _ _
  rw [(Q4Affine.recover _).2.mp h,Q4Bill.matrix,Q4Low.final,Q4Route.price,Q4Route.Y,e]
  rfl

end
end Akita.Q4ModelSum
