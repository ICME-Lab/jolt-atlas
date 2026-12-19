import Akita.Q4Matrix

/-! I0794. The column initial sum recovers the projected
active factors, except for one delayed Value contribution. -/
namespace Akita.Q4Contract
open Q4Field Q4Matrix Q4Cube EntryPrices Suffix Finset RowCheck
open Q4Carry (theta)
open scoped Q4Field
noncomputable section
variable {I : Type} [Fintype I]
variable (a : Data I) (x : RowPt) (u : ActPt) (d l : E)

def dot (m : Matrix) (c : Col → E) (r : Lane) := ∑ k, m k r*c k
def rowSum (r : Lane) :=
  (∑ i, a.sel i r*dot a.mat (a.lin i) r)+
    ∑ j, (a.beta j r*dot a.mat (a.up j) r+a.val j r)*dot a.mat (a.out j) r
def initial := ∑ r, rowSum a r
omit [Fintype I] in
def directSum := project (direct a x) u

/--
id: F6206
from: [I0794, F5948, F6203]
keywords: [matrix row, Boolean corners, exact inputs, no padding assumptions]

At the start the selector and both factors are read at the
same physical row. The claim covers all 512 rows.
-/
theorem start : total (rows a)=initial a := by
  simp only [total,rows,linear,lhs,up,direct,out,atRow,folded,vertex,initial,rowSum,dot]

/--
id: F6207
from: [I0794, F5948, F6205]
keywords: [segment index, complete column sum, regrouping]

Summation over the column cube recovers the single contraction
over all four logical segments.
-/
theorem segments : total (columns a x u d l)=atRow a.mat x (coeff a x u d l) := by
  unfold total columns
  rw [sum_comm]
  simp only [Q4Matrix.segment,vertex,atRow,Fintype.sum_prod_type]

/--
id: F6208
from: [I0794, F4386, F6202]
keywords: [selector contraction, linear matrix reads, transpose]

The delayed linear part includes all selectors, including those
supported on only part of the last vocabulary tile.
-/
theorem transpose : atRow a.mat x (linCol a x)=linear a x := by
  simp only [atRow,linCol,linear,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F6209
from: [I0794, F6207, F6208, F4386]
keywords: [matrix columns, delayed summand, active up, down and output, separate Value]

The direct Value term is absent from the matrix tables. Its
projection is still needed when checking d in the next step.
-/
theorem columns :
    total (Q4Matrix.columns a x u d l)=
    theta u*linear a x+d*project (up a x) u+l*project (out a x) u := by
  rw [segments,← transpose,project,project]
  simp only [coeff,up,out,atRow,mul_add,mul_sum,sum_add_distrib,sum_mul]
  rw [← add_assoc]
  refine congrArg₂ (· + ·) (congrArg₂ (· + ·) ?_ ?_) ?_
  · exact sum_congr rfl fun _ _ => by ring
  · rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

omit [Fintype I] in
/--
id: F6210
from: [I0794, F6204, F6209]
keywords: [first active operand, additivity, delayed direct inputs]

Both differently sourced contributions are interpolated over
the same ten coordinates.
-/
theorem active : Q4Matrix.active a x u=
    (project (up a x) u+directSum a x u)*project (out a x) u := by
  simp only [Q4Matrix.active,project,lhs,add_mul,sum_add_distrib,directSum]

end
end Akita.Q4Contract
