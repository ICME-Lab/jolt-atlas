import Akita.RatioBox

/-! I0705. Two adjacent tests for a bracket of the exact optimum. -/
namespace Akita.RatioBracket
open RatioDirection
variable {I : Type} [Fintype I]

def score (x z : I → ℤ) (R t : ℤ) := num x z - t*den R z
def test (x h k : I → ℤ) (R a d : ℤ) :=
  code x d 1=h ∧ score x h R d ≤ 0 ∧ 0 < score x k R a

/--
id: F5125
from: [I0521, I0684, I0705, F4755, E05009]
keywords: [nearest direction, score envelope, integer trial, upper endpoint]

The upper direction is canonical. Its nonpositive score bounds every integer competitor.
-/
theorem ceiling (x h : I → ℤ) (R d : ℤ) (hd : 0<d)
    (rounds : code x d 1=h) (top : score x h R d ≤ 0) (z : I → ℤ) :
    1*num x z ≤ d*den R z := by
  have m := maximize x z R d 1 hd
  rw [rounds] at m
  unfold score at top
  linarith only [m,top]

/--
id: F5126
from: [I0684, I0705, F4754, F4756, F5125, E05009]
keywords: [rational optimum, lower witness, trial inequality, exact bracket]

Any positive witness below and the nearest upper test certify
the same half-open bracket of the optimum.
-/
theorem sound (x h k y : I → ℤ) (R a d p q : ℤ) (hr : 0<R) (hd : 0<d)
    (c : cert x y R p q) (t : test x h k R a d) :
    a*q<p ∧ p≤d*q := by
  have hq := c.2.1
  have u := ceiling x h R d hd t.1 t.2.1 y
  have l := t.2.2
  unfold score at l
  constructor
  · apply lt_of_mul_lt_mul_right _ (positive R k hr).le
    linear_combination q*l + upper _ _ _ _ _ c k
  · apply le_of_mul_le_mul_right _ (positive R y hr)
    linear_combination q*u - c.2.2.1

/--
id: F5127
from: [I0521, I0684, I0705, F3502, F4754, F4755, F4756, F5126, E05009]
keywords: [rational optimum, strict predecessor, integer ceiling, canonical pair]

If the ratio is in the bracket, the two nearest directions witness it.
The optimum may lie exactly at the upper endpoint.
-/
theorem bracket (x y : I → ℤ) (R a d p q : ℤ) (hr : 0<R) (ha : 0<a)
    (hd : 0<d) (c : cert x y R p q) :
    test x (code x d 1) (code x a 1) R a d ↔ a*q<p ∧ p≤d*q := by
  refine ⟨sound _ _ _ _ _ _ _ _ _ hr hd c,?_⟩
  rintro ⟨l,u⟩
  refine ⟨rfl,?_,?_⟩
  · apply le_of_mul_le_mul_left _ c.2.1
    have pos := positive R (code x d 1) hr
    unfold score
    linear_combination upper _ _ _ _ _ c (code x d 1) + den R (code x d 1)*u
  · have pos := positive R y hr
    have ly : 0<score x y R a := by
      apply lt_of_mul_lt_mul_left _ c.2.1.le
      unfold score
      linear_combination den R y*l - c.2.2.1
    unfold score at ly ⊢
    linarith only [ly,maximize x y R a 1 ha]

/--
id: F5128
from: [I0684, I0705, F4761, F5125, E05009]
keywords: [integer radius, upper direction, absolute cap, axis test]

The packing radius follows from the upper test alone.
-/
theorem bounded (x h : I → ℤ) (R d : ℤ) (hr : 0<R) (hd : 0<d)
    (rounds : code x d 1=h) (top : score x h R d ≤ 0) :
    RatioBox.bounded h R := by
  have b := RatioBox.closed x R d 1 hr hd
    (fun z _ => ceiling x h R d hd rounds top z)
  rwa [rounds] at b

/--
id: F5129
from: [I0521, I0620, I0705, F4755, E05009]
keywords: [combined slack, endpoint difference, integer grid, denominator]

Both nonnegative score slacks fit together under the grid gap times
the denominator at the lower witness. No optimality of that witness is used.
-/
theorem budget (x h k : I → ℤ) (R a d : ℤ) (hd : 0<d)
    (t : test x h k R a d) :
    0 ≤ -score x h R d ∧ 0 ≤ score x k R a-1 ∧
    -score x h R d+(score x k R a-1)<(d-a)*den R k := by
  have m := maximize x k R d 1 hd
  rw [t.1] at m
  refine ⟨neg_nonneg.mpr t.2.1,by have l := t.2.2; omega,?_⟩
  unfold score
  linarith only [m]

end Akita.RatioBracket
