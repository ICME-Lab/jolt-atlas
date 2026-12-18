import Akita.Q4Lanes

/-! I0791. The seven scalar secondary entries of a head row. -/
namespace Akita.Q4Seven
open Q4Field Q4HeadLine Q4Lanes Q4Twist Q4State Finset
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section

abbrev Vec := Fin 7 → E
variable (f : Line) (w : Factors) (t : Vec)

def first : Vec := ![inc (H f),inc (q f)+1,inc (s f),inc (d f),inc (c f),
  inc (z f),inc (A f)-4295]
def second : Vec :=
  ![t 0*inc (H f),t 1*inc (V f)-t 6*inc (c f)+t 3*inc (s f),
    w.flag+t 2*(inc (s f)-1)-t 3+t 4*inc (b f)-64*t 5*inc (H f)+65536*t 6,
    w.divisor+t 6,w.carry+t 6,w.direct+t 5-t 6,4*t 0]
def charge := 32768*t 1+65536*t 6

/--
id: F6097
from: [I0791, F4496]
keywords: [finite sum, seven slots, fixed arity]

Order the seven scalar terms for the mixed coefficient.
-/
theorem sum (x : Vec) :
    (∑ i, x i)=x 0+x 1+x 2+x 3+x 4+x 5+x 6 := by
  simp [Fin.sum_univ_succ,add_assoc]

/--
id: F6098
from: [I0791, F4496, F6079, F6097]
keywords: [scalar overlay, fixed constant, seven discrepancies, energy]

The square term is counted once in the energy planes. Subtract
its restored energy here to recover all seven head tests.
-/
theorem decode (S : ℤ) :
    (∑ i, first f i*second f w t i)-128*t 0*(S:E)=
    combine w (inc (s f)) (inc (d f)) (inc (c f)) (inc (z f))+charge t+
      ∑ i, t i*inc (tests f S i) := by
  have u := TwoRotary.moment (inc (H f)) (inc (q f)) (inc (s f)) (inc (b f)) (inc (r f))
    (inc (z f)) (inc (A f)) (inc (V f)) (S:E) w.flag w.divisor w.carry w.direct
    (t 0) (t 1) (t 2) (t 3) (t 4) (t 5) (t 6)
  rw [sum,sum]
  simp [first,second,tests,combine,charge,c,d,map_ofNat] at *
  linear_combination u

/--
id: F6099
from: [I0791, F5492, F6097, F6095]
keywords: [terminal, arbitrary coefficients, seven slot transpose, row values]

Transpose both terminal scalar weights before sending the four
lane terms to the signed trace. The clock can already be included
in t. In particular flag and carry use the same signed correction.
-/
theorem transpose (a e : Vec) :
    let m := a 4-e 1*t 6
    (∑ i, (a i*first f i+e i*second f w t i)) =
      (a 0+e 0*t 0-64*e 2*t 5+64*a 3)*inc (H f)+a 6*inc (A f)+
      a 1*inc (q f)+e 1*t 1*inc (V f)+(a 2+e 1*t 3+e 2*t 2-m)*inc (s f)+
      a 3*inc (r f)+a 5*inc (z f)+(2*m+e 2*t 4)*inc (b f)+
      combine w (e 2) (e 3) (e 4) (e 5)+a 1+m-4295*a 6+
      e 2*(65536*t 6-t 2-t 3)+(e 3+e 4)*t 6+e 5*(t 5-t 6)+4*e 6*t 0 := by
  have u := RotaryMixed.row (inc (H f)) (inc (q f)) (inc (s f)) (inc (b f)) (inc (r f))
    (inc (z f)) (inc (A f)) (inc (V f)) w.flag w.divisor w.carry w.direct
    (t 0) (t 1) (t 2) (t 3) (t 4) (t 5) (t 6) (a 0) (a 1) (a 2) (a 3)
    (a 4) (a 5) (a 6) (e 0) (e 1) (e 2) (e 3) (e 4) (e 5) (e 6)
  rw [sum]
  simp [first,second,combine,c,d,map_ofNat] at *
  linear_combination u

variable {n : ℕ} (a : Candidate n) (g : Head) (p : Pos) (v : Weights)

/--
id: F6100
from: [I0791, F6096, F6098, F6084]
keywords: [full row, lane values, public offset, virtual range contribution]

The earlier range terms and all seven checks are recovered from
the secondary cells, the physical signed input energy and one
linear component. No component requires an honest rotation.
-/
theorem integrated :
    (∑ i, first (line a g p) i*second (line a g p) (factors a g p v) t i)-
      128*t 0*(norm a g p:E)+constant a g p v =
    desired a g p v+charge t+∑ i, t i*inc (errs a g p i) := by
  rw [decode,head]
  unfold errs
  abel

end
end Akita.Q4Seven
