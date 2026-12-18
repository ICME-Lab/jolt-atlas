import Akita.DiscreteRadius

/-! I0684. Fractional optimization over integer directions.
A rational scale has numerator p and positive denominator q. -/
namespace Akita.RatioDirection
open Finset
open RadiusCrossing (rn nearest)
variable {I : Type} [Fintype I]

def norm (h : I → ℤ) := ∑ i, (h i)^2
def num (x h : I → ℤ) := 2 * ∑ i, x i*h i
def den (R : ℤ) (h : I → ℤ) := R^2 + norm h
def code (x : I → ℤ) (p q : ℤ) (i : I) := rn (q*x i) p

def cert (x h : I → ℤ) (R p q : ℤ) :=
  0 < p ∧ 0 < q ∧ q*num x h=p*den R h ∧ code x p q=h

def optimal (x h : I → ℤ) (R : ℤ) :=
  ∀ z, num x z*den R h ≤ num x h*den R z

/--
id: F4754
from: [I0521, I0684, F3500, E04681]
keywords: [fractional denominator, squared radius, positive scale]

The denominator is positive on the whole integer code set.
-/
theorem positive (R : ℤ) (h : I → ℤ) (hr : 0 < R) : 0 < den R h := by
  unfold den norm
  positivity

/--
id: F4755
from: [I0521, I0684, F3498, F3499, E04681, E04683]
keywords: [separable quadratic, signed nearest integer, fractional subproblem, maximizing vector]

At any positive trial numerator the rounded vector maximizes
the parametric score over all integers without a coordinate cap.
-/
theorem maximize (x z : I → ℤ) (R p q : ℤ) (hp : 0 < p) :
    q*num x z-p*den R z ≤ q*num x (code x p q)-p*den R (code x p q) := by
  have f (v : I → ℤ) : ∑ i, (q*x i-p*v i)^2 =
      q^2*norm x-p*(q*num x v-p*norm v) := by
    simp only [norm,num,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have h : ∑ i, (q*x i-p*code x p q i)^2 ≤ ∑ i, (q*x i-p*z i)^2 :=
    sum_le_sum fun i _ => DiscreteRadius.best _ _ _ hp
  rw [f,f] at h
  apply le_of_mul_le_mul_left _ hp
  unfold den
  linarith only [h]

/--
id: F4756
from: [I0521, I0684, F3502, F4755, E04681]
keywords: [local certificate, single ratio, zero score, no predecessor]

A nearest vector whose scale equals its own ratio upper bounds
the ratio of every competitor.
-/
theorem upper (x h : I → ℤ) (R p q : ℤ) (c : cert x h R p q) (z : I → ℤ) :
    q*num x z ≤ p*den R z := by
  have a := maximize x z R p q c.1
  rw [c.2.2.2,c.2.2.1] at a
  linarith only [a]

/--
id: F4757
from: [I0684, F4754, F4756, E04681, E04836]
keywords: [global optimum, rational comparison, integer code]

The local certificate implies global optimality by cross multiplication.
-/
theorem optimum (x h : I → ℤ) (R p q : ℤ) (hr : 0 < R) (c : cert x h R p q) :
    optimal x h R := by
  intro z
  apply le_of_mul_le_mul_left _ c.2.1
  have pd := positive R h hr
  linear_combination den R h * upper x h R p q c z - den R z * c.2.2.1

omit [Fintype I] in
/--
id: F4758
from: [I0446, I0684, F3039, E04681]
keywords: [rational scale, equivalent fractions, signed ties, rescaling invariance]

A positive rescaling of a fraction preserves its canonical
nearest code, including negative half ties.
-/
theorem invariant (x : I → ℤ) (p q s t : ℤ) (hp : 0 < p) (hs : 0 < s)
    (eq : p*t=s*q) : code x p q = code x s t := by
  funext i
  let z := code x p q i
  have a := (nearest (q*x i) p z hp).mp rfl
  have h : rn (t*x i) s = z := by
    rw [nearest _ _ _ hs]
    constructor
    · apply le_of_mul_le_mul_left _ hp
      linear_combination s*a.1 - 2*x i*eq
    · apply lt_of_mul_lt_mul_left _ hp.le
      linear_combination s*a.2 + 2*x i*eq
  exact h.symm

/--
id: F4759
from: [I0684, F4754, F4756, F4758, E04681, E04836]
keywords: [canonical direction, ratio uniqueness, stationary nearest code, tie resolution]

The maximizing score can tie between integer codes. All certified
directions agree both on the ratio and on the selected code.
-/
theorem unique (x h k : I → ℤ) (R p q s t : ℤ) (hr : 0 < R)
    (c : cert x h R p q) (d : cert x k R s t) : p*t=s*q ∧ h=k := by
  have one (v : I → ℤ) (a b u w : ℤ) (hb : 0 < b)
      (eq : b*num x v = a*den R v) (ok : w*num x v ≤ u*den R v) :
      a*w ≤ u*b := by
    apply le_of_mul_le_mul_left _ (positive R v hr)
    linear_combination b*ok - w*eq
  have eq : p*t=s*q := le_antisymm
    (one _ _ _ _ _ c.2.1 c.2.2.1 (upper _ _ _ _ _ d h))
    (one _ _ _ _ _ d.2.1 d.2.2.1 (upper _ _ _ _ _ c k))
  exact ⟨eq,c.2.2.2.symm.trans ((invariant x p q s t c.1 d.1 eq).trans d.2.2.2)⟩

end Akita.RatioDirection
