import Akita.Q4Places

/-! I0791. Return both virtual rotation words to one common row
of seven products without equating the two range coordinates. -/
namespace Akita.Q4Lanes
open Q4Field Q4Twist Q4HeadLine Q4State Finset
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section

structure Weights where
  lower : J → E
  upper : J → E

structure Factors where
  flag : E
  divisor : E
  carry : E
  direct : E

def j := inc half
def k := inc inv
def plain (u v x a : E) := u*(x-j)+(v+u)*a
def component (u v x a o : E) : Factors where
  flag := u*(j+65536-a)+v*(x-a)
  divisor := u*(j-o-k*a)
  carry := -u*k*a
  direct := u*(k*a-1)+v*(j-o)
def combine (w : Factors) (i h m n : E) := i*w.flag+h*w.divisor+m*w.carry+n*w.direct

/--
id: F6093
from: [I0791, F6080, F5917]
keywords: [public inverse, half, radix, extension]

The two constants in the lane coefficients are valid after
embedding in the extension.
-/
theorem constants : 2*j=1 ∧ 65536*k=1 := by
  have a : 2*half=1 := by decide
  have b : 65536*inv=1 := mul_inv_cancel₀ (by decide)
  exact ⟨by simpa only [map_mul,map_one,map_ofNat] using congrArg inc a,
    by simpa only [map_mul,map_one,map_ofNat] using congrArg inc b⟩

/--
id: F6094
from: [I0791, F4495, F6080, F6093]
keywords: [auxiliary slot, lane transpose, contracted digits, unrelated points]

At a channel the two virtual digits decompose into a linear
read and four coefficients for the scalar products. The lower
weight u and the upper weight v are arbitrary.
-/
theorem expand (f : Line) (u v : E) (x a o : Base) :
    u*inc (lo f x o a)+v*inc (hi f x o a) =
      plain u v (inc x) (inc a)+combine (component u v (inc x) (inc a) (inc o))
        (inc (s f)) (inc (d f)) (inc (c f)) (inc (z f)) := by
  have b := constants.2
  unfold k at b
  simp only [lo,hi,plain,combine,component,k,j,map_add,map_mul,map_sub,map_one,map_ofNat]
  linear_combination (u*inc a-inc (s f)*u*inc a)*b

/--
id: F6095
from: [I0791, F5491, F6093, F6094]
keywords: [terminal lane, signed rotor, physical auxiliary, two independent points]

The scalar weights at the new terminal point can be independent
of the row values. The same transpose returns to the three
physical reads with the signs of the reader.
-/
theorem terminal (u v x a o i h m n : E) :
    plain u v x a+combine (component u v x a o) i h m n=
    (u+i*v)*x+((1-i)*(u+v)+k*u*(n-h-m))*a-(h*u+n*v)*o+
    u*(-j+i*(j+65536)+h*j-n)+n*v*j := by
  have e := RotaryMixed.lanes j k u v x a o i h m n constants.2
  rw [constants.2,one_mul,one_mul] at e
  unfold plain combine component
  linear_combination e

variable {n : ℕ} (a : Candidate n) (g : Head) (t : Pos) (w : Weights)
def constant := ∑ i, plain (w.lower i) (w.upper i) (inc (input a g t i)) (inc (aux a g t i))
def lane (i : J) := component (w.lower i) (w.upper i)
  (inc (input a g t i)) (inc (aux a g t i)) (inc (rotor a g t i))
def factors : Factors where
  flag := ∑ i, (lane a g t w i).flag
  divisor := ∑ i, (lane a g t w i).divisor
  carry := ∑ i, (lane a g t w i).carry
  direct := ∑ i, (lane a g t w i).direct
def desired := ∑ i, (w.lower i*inc (low a g t i)+w.upper i*inc (high a g t i))

/--
id: F6096
from: [I0791, F6094, F6083]
keywords: [head, range term, lower, upper, 128 lanes]

Assemble the whole row with two arbitrary range weight vectors,
preserving the exact scalar needed by the earlier checks.
-/
theorem head :
    desired a g t w=constant a g t w+combine (factors a g t w)
      (inc (s (line a g t))) (inc (d (line a g t))) (inc (c (line a g t))) (inc (z (line a g t))) := by
  simp only [desired,constant,low,high,combine,factors,lane,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => expand ..

end
end Akita.Q4Lanes
