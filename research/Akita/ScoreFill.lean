import Akita.RetainRow

/-! I0719. Fill an unused integer score by a single new coordinate. -/
namespace Akita.ScoreFill
open Finset KeepPrice
open RadiusCrossing (rn nearest)

def peak (d x : ℤ) := value x d (rn x d)

/--
id: F5435
from: [I0712, I0719, F5275, E05159]
keywords: [nearest integer, maximum score, scalar energy, support lines]

Every integer tangent is below the attained scalar maximum.
-/
theorem tangent (d x z : ℤ) (hd : 0<d) : value x d z≤peak d x :=
  sub_nonneg.mp (KeepPrice.nonneg x d (rn x d) z hd rfl)

/--
id: F5436
from: [I0719, F5435, E05159]
keywords: [nonnegative maximum, squared input, complete square]

The maximum is nonnegative and its scaled value is at most x².
-/
theorem sandwich (d x : ℤ) (hd : 0<d) : 0≤peak d x ∧ d*peak d x≤x^2 := by
  constructor
  · simpa [value] using tangent d x 0 hd
  · unfold peak value
    nlinarith only [sq_nonneg (x-d*rn x d)]

/--
id: F5437
from: [I0719, F3039, E05159]
keywords: [exact multiple, score endpoint, integer rounding]

On exact multiples the upper bound is attained.
-/
theorem endpoint (d h : ℤ) (hd : 0<d) : peak d (d*h)=d*h^2 := by
  have e : rn (d*h) d=h := (nearest _ _ _ hd).mpr (by omega)
  unfold peak value
  rw [e]
  ring

/--
id: F5438
from: [I0719, F3039, F5435, E05159]
keywords: [discrete increment, upper slope, integer envelope, scalar budget]

Testing the right optimizer at the left argument bounds the
increment on the whole upper half-line ending at dR.
-/
theorem step (d R x : ℤ) (hd : 0<d) (cap : x+1≤d*R) :
    peak d (x+1)≤peak d x+2*R := by
  let h := rn (x+1) d
  have lo := ((nearest (x+1) d h hd).mp rfl).1
  have high : h≤R := by
    by_contra! e
    have k := mul_le_mul_of_nonneg_left (show R+1≤h by omega) hd.le
    linarith only [lo,k,hd,cap]
  change value (x+1) d h≤_
  have e := tangent d x h hd
  unfold value at e ⊢
  linarith only [e,high]

/--
id: F5439
from: [I0719, F5438, E05159]
keywords: [last affordable point, discrete intermediate value, bounded upward jumps]

A bound on upward jumps suffices. Downward jumps and skipped
integer levels are allowed.
-/
theorem interval (f : ℤ → ℤ) (u A B : ℤ) (hu : 0≤u) (hp : 0<B)
    (lo : f 0≤A) (hi : A≤f u)
    (stepBound : ∀ i, 0 ≤ i → i+1 ≤ u → f (i+1) ≤ f i+B) :
    ∃ x, 0≤x ∧ x≤u ∧ f x≤A ∧ A<f x+B := by
  classical
  let s := (Icc 0 u).filter fun i => f i≤A
  have ne : s.Nonempty := ⟨0,mem_filter.mpr ⟨mem_Icc.mpr ⟨le_rfl,hu⟩,lo⟩⟩
  let x := s.max' ne
  have ok := mem_filter.mp (s.max'_mem ne)
  have h : 0≤x ∧ x≤u := mem_Icc.mp ok.1
  refine ⟨x,h.1,h.2,ok.2,?_⟩
  by_cases eq : x=u
  · rw [eq]
    omega
  · have up : x+1≤u := by omega
    have fail : A<f (x+1) := by
      by_contra! yes
      have m : x+1 ∈ s := mem_filter.mpr ⟨mem_Icc.mpr ⟨by omega,up⟩,yes⟩
      exact (lt_add_one x).not_ge (le_max' s _ m)
    exact fail.trans_le (stepBound x h.1 up)

/--
id: F5440
from: [I0719, F5437, F5438, F5439, E05159]
keywords: [one-coordinate fill, score deficit, integral radius]

Every budget up to dR² can be filled to within 2R−1 by a
nonnegative bounded input, for either divisor parity.
-/
theorem fill (d R A : ℤ) (hd : 0<d) (hr : 0<R) (lo : 0≤A) (hi : A≤d*R^2) :
    ∃ x, 0≤x ∧ x≤d*R ∧ peak d x≤A ∧ A<peak d x+2*R := by
  refine interval (peak d) (d*R) A (2*R) (by positivity) (by positivity) ?_
    (by rwa [endpoint _ _ hd]) (fun x _ => step d R x hd)
  have e := endpoint d 0 hd
  simpa using (show peak d (d*0)≤A by rw [e]; simpa using lo)

end Akita.ScoreFill
