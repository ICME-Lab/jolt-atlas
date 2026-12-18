import Akita.Q4Prefix

/-! I0789. Actual output and down contractions against the same
channel point. Only the centered differences use the mass table. -/
namespace Akita.Q4Readout
open Q4Field Q4Raw Q4State Q4Packing Q4Prefix Q4Attention Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ} (a : Candidate k) (p : Probe)

def down (l : Layer) (t : Pos) (j : Q4Gate.J) :=
  ∑ i, weight p (2*l.val+2) t i*inc ((a.m.ff l).down i j)
def output (l : Layer) (t : Pos) (c : Q4Attention.Channel) :=
  64*∑ i, weight p (2*l.val+1) t i*inc ((a.m.attention l).output i c)
def gate (g : Gate) := down a p g.1 g.2.1 g.2.2*inc (up a g.1 g.2.1.val g.2.2)
def base (l : Layer) (t : Pos) (c : Q4Attention.Channel) :=
  inc (Q4State.val a l t.val c (Q4Mass.last t.val))
def value (l : Layer) (t : Pos) (c : Q4Attention.Channel) (j : Q4Mass.Time t.val) :=
  inc (Q4State.val a l t.val c j)
def difference (g : Q4Packing.Head) (t : Pos) (j : Q4Mass.Time t.val) :=
  ∑ i, output a p g.1 t (g.2,i)*(value a g.1 t (g.2,i) j-base a g.1 t (g.2,i))
def baseline (l : Layer) (t : Pos) :=
  ∑ c, output a p l t c*(4096*base a l t c)
def ff (l : Layer) (t : Pos) :=
  ∑ j, gate a p (l,t,j)*inc (label a l t.val j)
def qa (l : Layer) (q : Q) (t : Pos) :=
  ∑ j, difference a p (l,q) t j*inc (now a (l,q) t.val j)

/--
id: F6033
from: [I0789, F6030, F6023]
keywords: [feed-forward, gate coefficient, Up, Down, lookup weight]

The gate coefficient contains both linear weight reads. The
registered activation appears only as the label of this key.
-/
theorem transferFF (l : Layer) (t : Pos) :
    feed a p l t=ff a p l t := by
  simp only [feed,ffn,ff,gate,down,map_sum,map_mul,mul_sum,sum_mul,mul_assoc]
  exact sum_comm

/--
id: F6034
from: [I0789, F6030, F6026]
keywords: [attention output, contraction, centered value, factor 64]

The grouping and factor of 64 are applied before evaluating
the resulting sum of centered value terms.
-/
theorem transferO (l : Layer) (t : Pos) :
    Q4Prefix.att a p l t=∑ c, output a p l t c*
      inc (center (now a (l,c.1) t.val) (Q4State.val a l t.val c)) := by
  simp only [Q4Prefix.att,attention,output,map_mul,map_sum,map_ofNat,mul_sum,sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun c _ => sum_congr rfl fun i _ => by ring

/--
id: F6035
from: [I0789, F6034, F5869]
keywords: [centered attention, predecessor mass, projection, zero diagonal]

The baseline has a fixed mass of 4096 even before the row tests.
The coefficient of the key at the query position is identically zero.
-/
theorem transferA (l : Layer) (t : Pos) :
    Q4Prefix.att a p l t=baseline a p l t+∑ q, qa a p l q t ∧
    ∀ q, difference a p (l,q) t (Q4Mass.last t.val)=0 := by
  constructor
  · rw [transferO]
    simp only [center,map_add,map_mul,map_sub,map_sum,map_ofNat,
      mul_add,sum_add_distrib]
    apply congrArg (baseline a p l t + ·)
    rw [Fintype.sum_prod_type]
    apply sum_congr rfl
    intro q _
    unfold qa difference value base
    simp only [mul_sum,sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  intro q
  simp [difference,value,base]

def fixed := input a p+∑ l, ∑ t, baseline a p l t
def gates := ∑ g : Gate, gate a p g*inc (label a g.1 g.2.1.val g.2.2)
def heads := ∑ g : Q4Packing.Head, ∑ t, qa a p g.1 g.2 t

/--
id: F6036
from: [I0789, F6032, F6033, F6035, F6007]
keywords: [implicit state, two lookup families, prefix, centered update, fixed term]

A virtual state evaluation equals one fixed linear term and the
two disjoint sets of weighted label reads. This algebra does not
presume any crossing or word range.
-/
theorem exactRead :
    projected a p=fixed a p+gates a p+heads a p := by
  have e : gates a p=∑ l, ∑ t, ff a p l t := by
    unfold gates
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun l _ => Fintype.sum_prod_type _
  have f : heads a p=∑ l, ∑ t, ∑ q, qa a p l q t := by
    unfold heads
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun l _ => sum_comm
  rw [expand,e,f,fixed]
  have item (l t) := (transferA a p l t).1
  simp only [transferFF,item,sum_add_distrib]
  have order (b c d f : E) : b+((c+f)+d)=b+c+d+f := by abel
  exact order _ _ _ _

end
end Akita.Q4Readout
