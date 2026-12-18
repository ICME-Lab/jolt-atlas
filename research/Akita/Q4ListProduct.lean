import Akita.Q4ListValues

/-! I0790. The actual tied screen factors. Use one address per
active time and channel, with the low twelve bits for channels. -/
namespace Akita.Q4ListProduct
open Q4State Q4Field Q4List Q4ListValues Q4ListFault Q4Packing Q4Raw
  Q4Scatter Finset
open scoped Q4Field
noncomputable section

abbrev Cell := Pos × Channel
def address (c : Cell) := bits 22 (4096*c.1.val+c.2.val)
variable {k : ℕ} (a : Candidate k) (u : List Item) (x : Seed)
def cells := active a ×ˢ (univ : Finset Channel)
def Y (t : Pos) (i : Channel) : E := out a t i
def Q (t : Pos) (i : Channel) : E := (page a t).q i
def P (t : Pos) (i : Channel) :=
  ∑ j ∈ (page a t).ids, tag u x ⟨t,j⟩*(a.m.model.embedding j i:E)

def lhs (z : E) (c : Cell) := Y a c.1 c.2+z*Q a c.1 c.2
def rhs (b z : E) (c : Cell) := P a u x c.1 c.2+
  b*x.2 c.1*(Y a c.1 c.2-(2*S a c.1+z)*Q a c.1 c.2)
def left (z : E) := fill (cells a) address (lhs a z)
def right (b z : E) := fill (cells a) address (rhs a u x b z)
def announced (t : Pos) := ∑ j ∈ (page a t).ids, tag u x ⟨t,j⟩*((page a t).raw j:E)
def rowGoal (b z : E) (t : Pos) :=
  announced a u x t + x.2 t*b*(H a t-(z+S a t)^2*N a t)
def goal (b z cross : E) := cross*z+∑ t ∈ active a, rowGoal a u x b z t
def slope (b : E) (t : Pos) :=
  (∑ i, P a u x t i*Q a t i)-2*S a t*b*x.2 t*dn a t
def nuisance (b cross : E) := (∑ t ∈ active a, slope a u x b t)-cross

/--
id: F6069
from: [I0790, F6050]
keywords: [padded channel, 22 bits, product sumcheck, distinct addresses]

The index is in the cube for every physical cell. Its twelve
channel bits recover the column even in the last active row.
-/
theorem positions : Function.Injective address := by
  intro i j h
  have q := distinguish (n:=22) (4096*i.1.val+i.2.val) (4096*j.1.val+j.2.val)
    (by norm_num; omega) (by norm_num; omega) (congrFun h)
  exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))

/--
id: F6070
from: [I0790, F6067, F5837]
keywords: [tied matrix, raw integer, listed projection, true dot]

Subtracting the public scores from the constant score contribution
leaves the tagged discrepancy in each exact raw dot product.
-/
theorem tied (t : Pos) :
    (∑ i, P a u x t i*Y a t i)-announced a u x t=
      ∑ j ∈ (page a t).ids, tag u x ⟨t,j⟩*ds a ⟨t,j⟩ := by
  simp only [P,Y,announced,ds,HeadCover.dot,Int.cast_sum,Int.cast_mul,
    mul_sub,mul_sum,sum_mul,sum_sub_distrib,mul_assoc]
  rw [sum_comm]

/--
id: F6071
from: [I0790, F6066]
keywords: [gained state, coarse query, square, integer error, conversion]

Both true field moments are the images of the corresponding
integer expressions. This step does not bound the moments.
-/
theorem squares (t : Pos) :
    (∑ i, (Y a t i-S a t*Q a t i)^2)=actualH a t ∧
    (∑ i, Q a t i^2)=actualN a t := by
  simp only [actualH,actualN,Q,Y,S,HeadCover.sq,HeadCover.diff,one_mul,Int.cast_sum,
    Int.cast_pow,Int.cast_sub,Int.cast_mul,and_self]

/--
id: F6072
from: [I0790, F5487, F6070, F6071]
keywords: [single row, unknown cross total, scalar residual, cancellation]

The adjusted error is the coefficient of b at z zero. The
quadratic discrepancy is b times the negative norm error.
-/
theorem row (t : Pos) (b z : E) :
    (∑ i, lhs a z (t,i)*rhs a u x b z (t,i))-rowGoal a u x b z t =
    (∑ j ∈ (page a t).ids, tag u x ⟨t,j⟩*ds a ⟨t,j⟩)+b*(x.2 t*de a t)+
      z*slope a u x b t-z^2*(b*(x.2 t*dn a t)) := by
  have f := ScreenProduct.row univ (Y a t) (Q a t) (P a u x t) (S a t) (b*x.2 t) z
  rw [(squares a t).1,(squares a t).2] at f
  simp only [lhs,rhs]
  rw [f,← tied]
  unfold slope rowGoal de dn
  ring

/--
id: F6073
from: [I0790, F6053, F6067, F6068, F6069, F6072, F6064]
keywords: [padded product, exact screen, arbitrary cross, tag errors, actual reader]

Transpose all contributions, preserving the same adaptive cross
total across every row of the product.
-/
theorem reduce (b z cross : E)
    (ok : goal a u x b z cross=∑ i, left a z i*right a u x b z i) :
    Equation (problem a u) x b z (nuisance a u x b cross) := by
  unfold goal left right at ok
  rw [Q4Scatter.product _ _ _ _ positions.injOn,cells,sum_product] at ok
  have e := sum_congr (s₁:=active a) rfl (fun t _ => row a u x t b z)
  simp only [sum_sub_distrib,sum_add_distrib,← mul_sum] at e
  rw [Equation,scores,(moments a u x).1,(moments a u x).2,nuisance]
  linear_combination -ok-e

end
end Akita.Q4ListProduct
