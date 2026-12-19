import Akita.Q4CountPay

/-! I0805. Lift the two terminal points to one logical plane
vector, with disjoint time and lane axes in the two halves. -/
namespace Akita.Q4WordPlane
open Finset Q4Field Q4Bits Q4Linear Q4Low Q4Packing Q4Interval
  Q4Inventory Q4Words Q4Bags EntryPrices Suffix
open scoped Q4Field
noncomputable section

structure Prices where
  x : Bool → V E 30
  tag : Bool → E

def start (b : Bool) := if b then 2048 else 0
def side (p : ℕ) := decide (2048≤p)
def cell (p : ℕ) (t : Pos) (l : Lane) : Q4Words.Site := (Q4Raw.idx p,t,l)
variable (r : Prices)
def t (b : Bool) := (sample (r.x b)).time
def k (b : Bool) := (sample (r.x b)).col
def plane (p : ℕ) :=
  r.tag (side p)*(sample (r.x (side p))).plane (Q4Raw.idx p)
def charge (p : ℕ) (i : Pos) (j : Lane) :=
  t r (side p) i*k r (side p) j*plane r p
def flag (p : ℕ) : E := if 3069≤p then mark else 0
def readAt (f : Q4Words.Site → E) (p : ℕ) := ∑ i, ∑ j, charge r p i j*f (cell p i j)
def row (z : Source) (p : ℕ) := readAt r (inc ∘ z.word) p
def price (z : Source) (p n : ℕ) := ∑ i ∈ range n, row r z (p+i)
def marker (p n : ℕ) := ∑ i ∈ range n, plane r (p+i)*flag (p+i)

/--
id: F6455
from: [I0805, F6162, F6230]
keywords: [time vector, channel vector, plane weight, full tile]

The two low axes have mass one for arbitrary endpoints. In
particular the total weight of each plane is its scaled tag.
-/
theorem mass (b : Bool) (p : ℕ) :
    (∑ i, t r b i)=1 ∧ (∑ j, k r b j)=1 ∧
    (∑ i, ∑ j, charge r p i j)=plane r p := by
  have a (v) : (∑ i, t r v i)=1 := Q4Bits.mass (head 10 11 (tail 9 21 (r.x v)))
  have c (v) : (∑ j, k r v j)=1 := Q4Bits.mass (head 9 21 (r.x v))
  refine ⟨a _,c _,?_⟩
  simp only [charge,← sum_mul,← mul_sum,c,a,mul_one,one_mul]

/--
id: F6456
from: [I0805, F6229, F6266, F6272]
keywords: [address, both halves, physical coordinates, logical word]

The ordered tree leaf corresponding to a physical index
uses the upper or lower half without shifting either low axis.
-/
theorem place (b : Bool) (c : Cell) :
    address b (nat (addr c))=cell (start b+c.1.val) c.2.1 c.2.2 := by
  change address b (nat (Q4Scatter.bits 30 (524288*c.1.val+512*c.2.1.val+c.2.2.val)))=_
  rw [index _ (by norm_num; omega),address,Q4Raw.site,cell]
  simp only [Prod.mk.injEq,Fin.ext_iff,Q4Raw.idx,start]
  omega

/--
id: F6457
from: [I0805, F6230, F6456]
keywords: [logical plane, equality weights, local address, half selector]

One tag multiplies the corresponding projection even when the
two points or their values coincide.
-/
theorem weight (b : Bool) (c : Cell) :
    charge r (start b+c.1.val) c.2.1 c.2.2=r.tag b*mask (sample (r.x b)) c := by
  have h : side (start b+c.1.val)=b := by
    cases b <;> simp only [side,start,Bool.false_eq_true,if_false,if_true,zero_add,
      decide_eq_false_iff_not,decide_eq_true_eq] <;> omega
  have e : (Q4Raw.idx (start b+c.1.val) : Plane)=c.1 := by
    apply Fin.ext
    cases b <;> simp only [start,Bool.false_eq_true,if_false,if_true,Q4Raw.idx] <;> omega
  rw [charge,plane,h,e,t,k,mask]
  ring

/--
id: F6458
from: [I0805, F6241, F6456, F6457]
keywords: [word half, ordered terminal, MLE, scaled plane array]

Projection in leaf order gives the sum of the reader's
weighted plane reads on this half.
-/
theorem expand (b : Bool) (f : Q4Words.Site → E) :
    r.tag b*project (f ∘ (address b ∘ nat)) (r.x b)=
      ∑ i ∈ range 2048, readAt r f (start b+i) := by
  let g : Coef := fun c => f (cell (start b+c.1.val) c.2.1 c.2.2)
  have e : f ∘ (address b ∘ nat)=vector g := by
    funext y
    obtain ⟨c,rfl⟩ := addr.surjective y
    simp only [Function.comp_apply,place,vector,Equiv.symm_apply_apply,g]
  rw [e,point,pay,← Fin.sum_univ_eq_sum_range]
  simp only [Fintype.sum_prod_type,mul_sum]
  refine sum_congr rfl fun p _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [weight r b (p,i,j)]
  dsimp only [g]
  ring

/--
id: F6459
from: [I0805, F5919, F6455]
keywords: [typed alphabet, pole, wide marker, plane 3069]

A plane uses one alphabet. Only its public constant is
removed in reducing the typed key to a base-field word.
-/
theorem factorAt (z : Source) (v : E × E) (p : ℕ) (h : p<4096) :
    readAt r (factor z v) p=plane r p*v.1-row r z p-plane r p*flag p := by
  have a (i j) : (if wide (cell p i j) then mark else 0)=flag p := by
    simp only [wide,cell,Q4Raw.idx,Nat.mod_eq_of_lt h,decide_eq_true_eq,flag]
  rw [← (mass r false p).2.2]
  simp only [row,readAt,factor,Q4Field.code,a,Function.comp_apply,mul_sub,
    sum_sub_distrib,← sum_mul,sub_add_eq_sub_sub]

end
end Akita.Q4WordPlane
