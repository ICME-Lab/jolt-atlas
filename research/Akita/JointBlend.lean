import Akita.JointCount

/-! I0716. Combine two products and an arbitrary linear test. -/
namespace Akita.JointBlend
open Finset LowProjection JointRound
noncomputable section
variable {F I J U : Type} [Field F] [Fintype I] [Fintype J] [Fintype U]

structure Pair (F I J : Type) where
  h : I → J → F
  k : I → J → F
  p : I → J → F
  q : I → J → F
  a : I → F
  b : I → F

def inner (h p : I → J → F) := fun i => ∑ j, h i j*p i j
def bend (r : Pair F I J) := inner (r.k-r.h) (r.q-r.p)
def first (r : Pair F I J) := inner r.h r.p-r.a
def last (r : Pair F I J) := inner r.k r.q-r.b
def read (h : I → J → F) (m : U → I → J → F) := fun u => ∑ i, ∑ j, m u i j*h i j
def weight (m : U → I → J → F) (v : U → F) := fun i j => ∑ u, v u*m u i j
def left (r : Pair F I J) (w : I → F) (c : I → J → F) (t : F) :=
  ∑ i, ∑ j, (mix t (r.h i j) (r.k i j)*(w i*mix t (r.p i j) (r.q i j)+c i j) -
    t*c i j*(r.k i j-r.h i j))
def check (r : Pair F I J) (m : U → I → J → F) (w : I → F) (k : F) (y : U → F)
    (t : F) (v : U → F) :=
  left r w (weight m v) t =
    curve (AffineBatch.form r.a w) (AffineBatch.form r.b w) k t+AffineBatch.form y v

omit [Fintype I] in
/--
id: F5367
from: [I0154, I0716, F0734, E05119, E05124]
keywords: [row interpolation, product pair, single curvature, weighted products]

A row with the same multiplicative weight at both endpoints has
one curvature coefficient independent of all linear checks.
-/
theorem row (r : Pair F I J) (w : I → F) (t : F) (i : I) :
    (∑ j, w i*(mix t (r.h i j) (r.k i j)*mix t (r.p i j) (r.q i j))) =
      w i*curve (inner r.h r.p i) (inner r.k r.q i) (bend r i) t := by
  have e := WeightedRound.scalarRound univ (fun _ => (1:F))
    (r.h i) (r.p i) (r.k i) (r.q i) _ _ 0 t rfl rfl
  simp only [one_mul,sub_zero,zero_mul,add_zero] at e
  rw [← mul_sum,← e]
  rfl

/--
id: F5368
from: [I0716, F5367, E05123, E05124, E05128]
keywords: [shared multiplicand, linear correction, arbitrary matrix, sum interpolation]

One product and a linear correction evaluate the weighted product
round plus an arbitrary linear read of the first left operand.
-/
theorem split (r : Pair F I J) (w : I → F) (c : I → J → F) (t : F) :
    left r w c t =
    curve (AffineBatch.form (inner r.h r.p) w) (AffineBatch.form (inner r.k r.q) w)
      (AffineBatch.form (bend r) w) t + ∑ i, ∑ j, c i j*r.h i j := by
  have e (i : I) (j : J) :
      mix t (r.h i j) (r.k i j)*(w i*mix t (r.p i j) (r.q i j)+c i j) -
        t*c i j*(r.k i j-r.h i j) =
      w i*(mix t (r.h i j) (r.k i j)*mix t (r.p i j) (r.q i j))+c i j*r.h i j := by
    unfold mix
    ring
  unfold left
  simp_rw [e,sum_add_distrib,row]
  congr 1
  simp only [curve,WeightedRound.update,AffineBatch.form,LinearMap.coe_mk,AddHom.coe_mk,
    ← sum_sub_distrib,mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

/--
id: F5369
from: [I0504, I0716, F3407, E05124, E05128]
keywords: [linear reply, arbitrary masks, transposed weights, response projection]

The public weights can be combined before the source read.
-/
theorem transpose (h : I → J → F) (m : U → I → J → F) (v : U → F) :
    (∑ i, ∑ j, weight m v i j*h i j)=AffineBatch.form (read h m) v := by
  change _ = ∑ u, v u*(∑ i, ∑ j, m u i j*h i j)
  simp only [weight,mul_sum,sum_mul]
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun u i => ∑ j, v u*(m u i j*h i j))]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_assoc _ _ _

/--
id: F5370
from: [I0716, F5359, F5360, F5368, F5369, E05124, E05128]
keywords: [actual equation, discrepancy, arbitrary auxiliary reply, joint reduction]

The literal one-product equation is exactly the counted discrepancy
test, including the sign of the jump correction and arbitrary replies.
-/
theorem reduce (r : Pair F I J) (m : U → I → J → F) (w : I → F)
    (k : F) (y : U → F) (t : F) (v : U → F) :
    check r m w k y t v ↔
    test (AffineBatch.form (first r) w) (AffineBatch.form (last r) w)
      (AffineBatch.form (bend r) w-k) (read r.h m-y) t v := by
  rw [check,split,transpose,test]
  have e {A : Type} [Fintype A] (a b z : A → F) :
      AffineBatch.form (a-b) z=AffineBatch.form a z-AffineBatch.form b z := by
    change (∑ i, z i*(a i-b i))=(∑ i, z i*a i)-(∑ i, z i*b i)
    simp [mul_sub,sum_sub_distrib]
  rw [first,last,e,e,e,← sub_eq_zero]
  unfold curve WeightedRound.update
  constructor <;> intro h <;> linear_combination h

/--
id: F5371
from: [I0716, F5370, E05128]
keywords: [honest curvature, exact answers, joint acceptance]

The honest answers and the sole weighted curvature pass for every draw.
-/
theorem honest (r : Pair F I J) (m : U → I → J → F) (w : I → F)
    (t : F) (v : U → F) (a : first r=0) (b : last r=0) :
    check r m w (AffineBatch.form (bend r) w) (read r.h m) t v := by
  rw [reduce,a,b]
  simp [test,curve,WeightedRound.update,AffineBatch.form]

end
end Akita.JointBlend
