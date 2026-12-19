import Akita.Q4CountIndex

/-! I0801. Explicit signed files for the original digit_end. -/
namespace Akita.Q4DigitGrid
open Q4Axes Q4Bits Q4Field Q4CountIndex Q4Linear Q4Grid Q4Packing Q4Interval
  Q4Raw Q4Words Q4Bags Q4Low Q4Store Suffix EntryPrices Finset
open scoped Q4Field
noncomputable section

abbrev Point (q : Bool) := V E (19+top q+1)
variable {q : Bool} (y : Point q)
def select := tail (19+top q) 1 y 0
def left := 1-select y
def coord := head (19+top q) 1 y
def tile := head 19 (top q) (coord y)
def p (j : Strip q) := wt (tail 19 (top q) (coord y)) j.val
def t (i : Pos) := wt (tail 9 10 (tile y)) i.val
def k (l : Lane) := wt (head 9 10 (tile y)) l.val
def localAt (a : ℕ → E) (n : ℕ) := left y*a n+select y*a (2^(19+top q)+n)

/--
id: F6380
from: [I0801, F6371, F6372, F6373, F6374, F6376]
keywords: [digit tree, final selector, 19 axes, physical array, interpolation]

First interpolate the operation bit. Distribute the constant and
the fixed price inside the same three sums as a signed grid.
-/
theorem expand (a : ℕ → E) (r v : E) :
    r*(v-project (a ∘ nat) y)=
      ∑ j, ∑ i, ∑ l, p y j*(t y i*(k y l*(r*(v-localAt y a (offset q j i l))))) := by
  rw [numeric,high,block (n:=19) (m:=top q),intercept]
  refine sum_congr rfl fun j _ => ?_
  rw [block (n:=9) (m:=10),intercept,mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [intercept,mul_sum,mul_sum]
  rfl

variable (s : Source) (x : Raw) (z : E × E)
def first (q : Bool) (n : ℕ) :=
  gate (put s x) z (Q4Inventory.label q n)
def base := left y+select y*z.2
def factor := left y*(z.1-1)-select y
def part (j : Strip q) := factor y z-left y*(markAt q+bank q j)

/--
id: F6381
from: [I0801, F6376, F6378, F6379, F6380]
keywords: [count gate, interpolation, marked key, signed raw value]

The public value is the left mass plus the selector times pole
two. The linear part uses the exact coefficient from ranges.rs.
-/
theorem value (j : Strip q) (i : Pos) (l : Lane) :
    localAt y (first s x z q) (offset q j i l)=base y z+
      (part y z j-left y*time q i-left y*l.val)*source x (plane q j,i,l) := by
  have a := address q j i l false
  have b := address q j i l true
  simp only [Bool.false_eq_true,if_false,zero_add] at a
  simp only [if_true] at b
  simp only [localAt,first,a,b,Q4Bags.gate,Bool.false_eq_true,if_false,if_true,
    Q4CountIndex.entry,Q4CountIndex.key,base,part,factor]
  ring

variable (r : E)
def main : Grid := flat (plane q) (t y) (k y) (fun j => r*p y j*part y z j)
def low : Grid := flat (plane q) (fun i => t y i*(-(time q i:E)))
  (k y) (fun j => r*p y j*left y)
def neg : Grid := flat (plane q) (t y) (fun l => k y l*(-(l.val:E)))
  (fun j => r*p y j*left y)
def weights := grid (main y z r)+grid (low y r)+grid (neg y r)
def scalar (v : E) := r*(v-left y-select y*z.2)

/--
id: F6382
from: [I0801, F6246, F6375, F6380, F6381]
keywords: [three grids, signed price, both alphabets, deployed count terminal]

The actual constant and the three grids have exactly the price
of the tagged count discrepancy on the physical table.
-/
theorem terminal (v : E) :
    scalar y z r v-pay (source x) (weights y z r)=
      r*(v-project (first s x z q ∘ nat) y) := by
  have same : scalar y z r v=r*(v-project ((fun _ => base y z) ∘ nat) y) := by
    rw [numeric,Q4Axes.fold]
    simp only [← mul_sum,Q4Bits.mass,mul_one,scalar,base]
    ring
  rw [same,expand,expand,weights,Q4Linear.append,Q4Linear.append,main,low,neg,
    uniform,uniform,uniform]
  simp only [← sum_add_distrib,← sum_sub_distrib]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => sum_congr rfl fun l _ => ?_
  rw [value]
  have constant (n) : localAt y (fun _ => base y z) n=base y z := by
    rw [localAt,left]
    ring
  rw [constant]
  ring

end
end Akita.Q4DigitGrid
