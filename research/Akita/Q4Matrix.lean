import Akita.Q4Unroll
import Akita.MatrixTerminal

/-! I0794. The three nested matrix checks. Matrix entries are
logical values after the registered corrections. -/
namespace Akita.Q4Matrix
open Q4Field Q4Cube RowCheck Suffix EntryPrices Finset
open Q4Carry (theta)
open scoped Q4Field
noncomputable section

abbrev Seg := Fin 4
abbrev Col := Seg × Row 21
abbrev Index := Row 10
abbrev Lane := Row 9
abbrev RowPt := V E 9
abbrev ActPt := V E 10
abbrev ColPt := V E 21
abbrev Matrix := Col → Lane → E

structure Data (I : Type) where
  mat : Matrix
  sel : I → Lane → E
  lin : I → Col → E
  beta : Index → Lane → E
  up : Index → Col → E
  out : Index → Col → E
  val : Index → Lane → E

variable {I : Type} [Fintype I] (a : Data I)
variable (x : RowPt) (u : ActPt) (y : ColPt)
def folded (m : Matrix) (x : RowPt) (k : Col) := project (m k) x
def atRow (m : Matrix) (x : RowPt) (c : Col → E) := ∑ i, folded m x i*c i
def linear := ∑ i, project (a.sel i) x*atRow a.mat x (a.lin i)
def up (j : Index) := project (a.beta j) x*atRow a.mat x (a.up j)
def direct (j : Index) := project (a.val j) x
def out (j : Index) := atRow a.mat x (a.out j)
def lhs (j : Index) := up a x j+direct a x j
def rows := linear a x+∑ j, lhs a x j*out a x j
def active := project (lhs a x) u*project (out a x) u
def linCol (k : Col) := ∑ i, project (a.sel i) x*a.lin i k

def coeff (d l : E) (k : Col) :=
  theta u*linCol a x k+
    ∑ j, eqWeight u j*(d*project (a.beta j) x*a.up j k+l*a.out j k)
def segment (m : Matrix) (x : RowPt) (y : ColPt) (i : Seg) :=
  project (fun j => folded m x (i,j)) y
def columns (d l : E) (y : ColPt) :=
  ∑ i, segment a.mat x y i*project (fun j => coeff a x u d l (i,j)) y

omit [Fintype I] in
/--
id: F6202
from: [I0794, F5945, F5946, F5947]
keywords: [logical matrix, fixed projected input, degree, arbitrary linear combination]

The coefficients can depend on all earlier challenges. For the
next row draw they are constant on the candidate being reduced.
-/
theorem multilinear (m : Matrix) (c : Col → E) : Low 1 9 (fun t => atRow m t c) :=
  sumLow univ (fun i t => folded m t i*c i)
    (fun i _ => (mle (m i)).mul (constant (c i)))

/--
id: F6203
from: [I0794, F5943, F5944, F5945, F5946, F6202]
keywords: [cubic row, linear terms, active pairs, direct Value, selectors]

Only an independent selector times two folded matrix terms can
require degree three. The Value contributions have degree two.
-/
theorem cubic : Low 3 9 (rows a) := by
  have l : Low 2 9 (linear a) := sumLow univ
    (fun i t => project (a.sel i) t*atRow a.mat t (a.lin i))
    fun _ _ => (mle _).mul (multilinear _ _)
  apply (l.mono (by decide : 2≤3)).add
  apply sumLow univ (fun i t => lhs a t i*out a t i)
  intro i _
  have b : Low 2 9 (fun t => up a t i) := (mle _).mul (multilinear _ _)
  exact (b.add ((mle (a.val i)).mono (by decide : 1≤2))).mul (multilinear _ _)

omit [Fintype I] in
/--
id: F6204
from: [I0794, F5949, F6202]
keywords: [active product, degree two, projected factor, power of two padding]

Once the row is fixed the two factors can be interpolated
independently over all 1024 slots.
-/
theorem pair : Low 2 10 (active a x) ∧
    total (active a x)=∑ j, lhs a x j*out a x j := dot _ _

/--
id: F6205
from: [I0794, F5946, F5949, F6202]
keywords: [four segments, quadratic columns, simultaneous reads, 21 coordinates]

The same column point is used on all four segments. Degrees
combine by a sum and do not grow with the number of segments.
-/
theorem quadratic (d l : E) : Low 2 21 (columns a x u d l) := by
  apply sumLow univ (fun i t =>
    segment a.mat x t i*project (fun j => coeff a x u d l (i,j)) t)
  intro i _
  exact (dot _ _).1

end
end Akita.Q4Matrix
