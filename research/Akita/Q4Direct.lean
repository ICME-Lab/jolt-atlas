import Akita.Q4WordBook

/-! I0805. Unsigned reads of the actual signed table. Retain a
separate correction for the stored copy in plane 1945. -/
namespace Akita.Q4Direct
open Q4Field Q4Packing Q4WordPlane Q4Linear Q4Low Q4Raw Q4Words Finset
open scoped Q4Field
noncomputable section

variable (r : Prices) (x : Raw)
def atWord (p : ℕ) (i : Pos) (j : Lane) := inc (word x p i.val j.val)
def atTime (p : ℕ) (i : Pos) :=
  ∑ j, t r false i*k r false j*plane r p*atWord x p i j
def base (p : ℕ) := ∑ i, atTime r x p i
def total (p n : ℕ) := ∑ j ∈ range n, base r x (p+j)
def tile (p n : ℕ) :=
  Q4Axes.flat (n:=n) (fun i => idx (p+i.val)) (t r false) (k r false)
    (fun i => plane r (p+i.val))

/--
id: F6465
from: [I0805, F6015, F6229]
keywords: [signed trace, bias, physical address, field lift]

Reading an unsigned label at a fixed physical site only adds
the base bias to the signed coefficient, before any range test.
-/
theorem biased (p : ℕ) (i : Pos) (j : Lane) :
    atWord x p i j=source x (idx p,i,j)+32768 := by
  have e {n} [NeZero n] (l : Fin n) : idx l.val=l := Fin.ext (Nat.mod_eq_of_lt l.isLt)
  simp only [atWord,word,signed,e,source,map_add,map_ofNat]

/--
id: F6466
from: [I0805, F6249, F6375, F6465]
keywords: [uniform grid, physical signed charge, unsigned planes, time by lane]

One flat grid with repeated chunk coefficients transposes
the whole contiguous batch, retaining its scalar bias.
-/
theorem grid (p n : ℕ) :
    Q4Grid.cost (tile r p n)+pay (source x) (Q4Grid.grid (tile r p n))=total r x p n := by
  rw [Q4Grid.mass,tile,Q4Axes.uniform,Q4Axes.uniform,total,← Fin.sum_univ_eq_sum_range]
  simp only [Q4Linear.mask,Q4Grid.constant,mul_one,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun l _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [biased]
  ring

/--
id: F6467
from: [I0805, F6015, F6458]
keywords: [same site, time axis, lane axis, logical word]

The natural address of an in-range time and lane agrees with
the logical cell used by the plane sum.
-/
theorem atCell (p : ℕ) (i : Pos) (j : Lane) :
    Q4Raw.site p i.val j.val=cell p i j := by
  simp only [Q4Raw.site,Q4WordPlane.cell,Q4Raw.idx,Nat.mod_eq_of_lt i.isLt,
    Nat.mod_eq_of_lt j.isLt]

def item (z : Source) (p : ℕ) (i : Pos) :=
  ∑ j, charge r p i j*inc (z.word (cell p i j))
variable {x} {z : Source}

/--
id: F6468
from: [I0805, F6017, F6467]
keywords: [direct linkage, biased digit, unsigned row, before membership]

Direct cells refer to the unsigned values even when the
underlying residues do not yet have short representatives.
-/
theorem direct (u : Linked x z) (p : ℕ) (i : Pos) (h : Direct p i.val) :
    item r z p i=atTime r x p i := by
  have f : side p=false := by
    rw [side,decide_eq_false_iff_not]
    unfold Direct at h
    omega
  refine sum_congr rfl fun j _ => ?_
  rw [← atCell,u.direct _ _ _ h,charge,f,atWord]

/--
id: F6469
from: [I0805, F6466, F6468]
keywords: [direct interval, range price, all low planes, static bands]

The raw grid expansion agrees with the logical debit on any
interval consisting entirely of the linked direct cells.
-/
theorem run (u : Linked x z) (p n : ℕ)
    (h : ∀ j<n, ∀ i : Pos, Direct (p+j) i.val) :
    price r z p n=total r x p n := by
  simp only [price,total,base,row,readAt,Function.comp_apply]
  refine sum_congr rfl fun j hj => sum_congr rfl fun i _ => ?_
  exact direct r u _ i (h j (mem_range.mp hj) i)

end
end Akita.Q4Direct
