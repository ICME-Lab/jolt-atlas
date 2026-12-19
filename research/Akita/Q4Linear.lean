import Akita.Q4End
import Akita.TerminalTiles
import Akita.ReaderAxes

/-! I0796. Physical linear forms and the three final axes. -/
namespace Akita.Q4Linear
open Q4Field Q4Packing Q4Low Q4Bits Q4Scatter Finset Suffix EntryPrices
open scoped Q4Field
noncomputable section

abbrev Plane := Fin 2048
abbrev Chunk := Fin 4
abbrev Channel := Fin 128
abbrev Coef := Cell → E
structure Mask where
  col : Lane → E
  time : Pos → E
  plane : Plane → E

def sample (x : V E 30) : Mask :=
  ⟨fun k => wt (head 9 21 x) k.val,
   fun t => wt (head 10 11 (tail 9 21 x)) t.val,
   fun p => wt (tail 10 11 (tail 9 21 x)) p.val⟩
def mask (u : Mask) (c : Cell) := u.col c.2.2*u.time c.2.1*u.plane c.1
def pay (v a : Coef) := ∑ c, a c*v c

variable {I : Type} [Fintype I]

/--
id: F6241
from: [I0796, F6229, F6230]
keywords: [linear evaluation, ordered axes, physical address, coefficient mask]

The value on a three-axis mask has exactly the 30-coordinate
order of the signed check.
-/
theorem point (a : Coef) (x : V E 30) :
    project (vector a) x=pay (mask (sample x)) a := by
  rw [pay,project,← Equiv.sum_comp addr]
  simp only [vector,Function.comp_apply,Equiv.symm_apply_apply,location]
  rfl

/--
id: F6242
from: [I0796, F6052, F6241]
keywords: [occurrences, linear read, additive scatter, multiplicity]

The same identity serves both the original signed table and its
coefficient test. The same physical location may be used many times.
-/
theorem scatter (v : Coef) (e : I → Cell) (a : I → E) :
    pay v (fill univ e a)=∑ i, a i*v (e i) := Q4Scatter.linear _ _ _ _

def dot (a b : I → E) := ∑ i, a i*b i
def loc (j : Chunk) (k : Channel) : Lane := ⟨128*j.val+k.val,by omega⟩
def lanes (a : Lane → E) (j : Chunk) := fun k => a (loc j k)
structure Rank where
  p : Plane
  t : Pos → E
  c : Lane → E

variable (u : Mask)
def rank (r : Rank) : Coef :=
  fill (univ : Finset (Pos × Lane)) (fun i => (r.p,i)) (fun i => r.t i.1*r.c i.2)
def ranked (r : Rank) := dot r.t u.time*dot r.c u.col*u.plane r.p
def sparse (i : Cell) (v : E) : Coef := fun j => if j=i then v else 0

/--
id: F6243
from: [I0796, F6242, F5506]
keywords: [rank one, time, lane, plane, physical coefficient]

Independent factors are multiplied after contraction.
-/
theorem ranks (r : Rank) : pay (mask u) (rank r)=ranked u r := by
  rw [rank,scatter,Fintype.sum_prod_type,ranked,dot,dot,sum_mul,sum_mul]
  refine sum_congr rfl fun t _ => ?_
  rw [mul_sum,sum_mul]
  exact sum_congr rfl fun k _ => by simp only [mask]; ring

/--
id: F6244
from: [I0796, F6241, F6242]
keywords: [sparse accumulator, one cell, physical trace]

Sparse jumps project through the same weight as an ordinary cell.
-/
theorem spot (v : Coef) (i : Cell) (a : E) : pay v (sparse i a)=a*v i := by
  simp [pay,sparse,ite_mul]

/--
id: F6245
from: [I0796, F6242]
keywords: [unsigned bias, weight mass, signed rank, public correction]

The rank entry bias moves to the public scalar with the same
sign as the unsigned read in the residual.
-/
theorem bias (r : Rank) (v : Coef) :
    32768*(∑ t, r.t t)*(∑ k, r.c k)+pay v (rank r)=
    ∑ t, ∑ k, r.t t*r.c k*(v (r.p,t,k)+32768) := by
  rw [rank,scatter,Fintype.sum_prod_type,mul_sum _ r.t _,sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun _ _ => ?_
  rw [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F6246
from: [I0796, F6242]
keywords: [linear accumulator, pointwise sum, overlapping families]

Adding two charges preserves all contributions on either source.
-/
theorem append (v a b : Coef) : pay v (a+b)=pay v a+pay v b := by
  simp only [pay,Pi.add_apply,add_mul,sum_add_distrib]

/--
id: F6247
from: [I0796, F6242, F6246]
keywords: [linear accumulator, batch, array of coefficients]

A whole family of charges may use the same source.
-/
theorem collect (v : Coef) (a : I → Coef) : pay v (∑ i, a i)=∑ i, pay v (a i) := by
  simp only [pay,sum_apply,sum_mul]
  rw [sum_comm]

end
end Akita.Q4Linear
