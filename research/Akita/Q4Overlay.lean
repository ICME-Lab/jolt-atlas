import Akita.Q4Seven

/-! I0791. Three contributions share the same degree-one coefficient.
The energy and rotary terms need not have the same lane address. -/
namespace Akita.Q4Overlay
open Q4Twist Q4Field Q4State Finset Q4Places Q4Lanes
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section

abbrev Index := Head × Fin 7
abbrev Seed := Q4Bilinear.Coins Index Pos E
abbrev History := Q4Packing.Head → (t : Pos) → Q4Mass.Time t.val → E
structure Weights where
  lane : Head → Pos → Q4Lanes.Weights
  key : History

variable {n : ℕ} (a : Candidate n) (v : Weights) (x : Seed)
def tag (g : Head) (t : Pos) : Q4Seven.Vec := fun i => x.1 t*x.2 (g,i)
def query (h : Causal) :=
  inc (Q4Raw.rot a.x h.1.1 h.1.2.val h.2.1.val h.2.2)
def key (h : Causal) :=
  ∑ j, v.key h.1 h.2.1 j*inc (Q4Raw.rot a.x h.1.1 (32+(Q4Attention.group h.1.2).val)
    j.val h.2.2)
def causal := ∑ g, ∑ t, ∑ j, v.key g t j*inc (score a g t.val j)
def originalY (i : UnitCell) := inc (original a i.1 i.2.1 i.2.2)
def gain (i : UnitCell) :=
  -128*tag x i.1 i.2.1 0*(((proj a i.1).mul:E)^2)
def lhs : Other → E
  | .inl h => query a h
  | .inr i => Q4Seven.first (line a i.1 i.2.1) i.2.2
def rhs : Other → E
  | .inl h => key a v h
  | .inr i => Q4Seven.second (line a i.1 i.2.1) (factors a i.1 i.2.1 (v.lane i.1 i.2.1))
      (tag x i.1 i.2.1) i.2.2
def data := Q4Mixed.pair Q4Places.unit other (originalY a) (gain a x) (lhs a) (rhs a v x)

/--
id: F6101
from: [I0791, F6022, F6026, F6092]
keywords: [grouped keys, attention products, inclusive causal, contraction]

The distinct query reads handle the full history. The group
selects exactly the same rotated key as the earlier gap formula.
-/
theorem history : (∑ h : Causal, query a h*key a v h)=causal a v := by
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro g _
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro t _
  simp only [key,query,score,SquaredRadius.dot,Int.cast_sum,Int.cast_mul,map_mul,map_sum,
    mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F6102
from: [I0791, F5862, F6090, F6100]
keywords: [restored energy, head exponent, square term, power of two]

The restoration gain is squared before summing the energy of a
row. This uses only the signed physical Y word.
-/
theorem energy (g : Head) (t : Pos) :
    (∑ j : J, gain a x (g,t,j)*(originalY a (g,t,j))^2)=
      -(128*tag x g t 0*(norm a g t:E)) := by
  simp only [Q4Twist.norm,restored,SquaredRadius.energy,Q4Head.restore,Int.cast_sum,Int.cast_pow,
    Int.cast_mul,gain,originalY,map_intCast,mul_sum]
  rw [← sum_neg_distrib]
  exact sum_congr rfl fun _ _ => by ring

def owed := ∑ g, ∑ t, desired a g t (v.lane g t)
def linear := ∑ g, ∑ t, constant a g t (v.lane g t)
def fees := ∑ g, ∑ t, Q4Seven.charge (tag x g t)
def error (i : Index) (t : Pos) := inc (errs a i.1 t i.2)

/--
id: F6103
from: [I0791, F6037, F6100]
keywords: [row moments, global tag, separable clock, 10080 tags]

The row discrepancy carries the product of one of 10080 plane
tags and one of 1024 shared time weights.
-/
theorem mix : Q4Bilinear.mix (error a) x=
    ∑ g, ∑ t, ∑ i, tag x g t i*inc (errs a g t i) := by
  rw [Q4Bilinear.mix,Fintype.sum_prod_type]
  apply sum_congr rfl
  intro g _
  rw [sum_comm]
  simp only [tag,error,mul_assoc,mul_left_comm]

/--
id: F6104
from: [I0791, F6100, F6102, F6103]
keywords: [full head table, scalar checks, restoring exponent, linear term]

The square and all scalar entries account for the two virtual
words on the actual heads, with the earlier linear term restored.
-/
theorem rows :
    (∑ i : Scalar, lhs a (.inr i)*rhs a v x (.inr i))+
    (∑ i : UnitCell, gain a x i*(originalY a i)^2)+linear a v=
      owed a v+fees x+Q4Bilinear.mix (error a) x := by
  rw [mix]
  unfold linear owed fees
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type (fun i : UnitCell => gain a x i*(originalY a i)^2)]
  rw [← sum_add_distrib,← sum_add_distrib,← sum_add_distrib,← sum_add_distrib]
  apply sum_congr rfl
  intro g _
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type (fun i : Pos × J => gain a x (g,i)*(originalY a (g,i))^2)]
  rw [← sum_add_distrib,← sum_add_distrib,← sum_add_distrib,← sum_add_distrib]
  apply sum_congr rfl
  intro t _
  rw [energy,← sub_eq_add_neg]
  exact Q4Seven.integrated (tag x g t) a g t (v.lane g t)

/--
id: F6105
from: [I0791, F6085, F6090, F6092, F6101, F6104]
keywords: [entire middle coefficient, causal scores, virtual range, head identities]

The complete table recovers all three contributions on one trace.
The earlier terms may be arbitrary weights chosen before the tags.
-/
theorem total :
    Q4Mixed.middle (data a v x)+linear a v=
      causal a v+owed a v+fees x+Q4Bilinear.mix (error a) x := by
  rw [data,Q4Mixed.split _ _ _ _ _ _ unique secondary,Fintype.sum_sum_type]
  have h : (∑ g : Causal, lhs a (.inl g)*rhs a v x (.inl g))=causal a v := history a v
  rw [h]
  linear_combination rows a v x

end
end Akita.Q4Overlay
