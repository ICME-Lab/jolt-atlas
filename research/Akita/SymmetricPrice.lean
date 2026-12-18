import Akita.CoarseAuthor

/-! I0694. The least digit correction protecting every signed
symmetric cross is a nearest-integer quadratic score. -/
namespace Akita.SymmetricPrice
open RadiusCrossing (rn)

def score (K u r : ℤ) := 2*r*u-K*r^2
def price (K u : ℤ) := score K u (rn u K)
def v (K h u : ℤ) := K*h+u
def cost (K : ℤ) (f : ℤ → ℤ) (h u : ℤ) := 2*h*v K h u+f u
def pair (K h u k w : ℤ) := h*v K k w+k*v K h u

/--
id: F4861
from: [I0521, I0684, I0694, F3498, F4755, E04895, E04896]
keywords: [discrete conjugate, quadratic score, signed nearest integer, maximum]

The discrete quadratic conjugate at twice u is a single rounded
score. No restriction on the sign or magnitude of u is needed.
-/
theorem best (K u r : ℤ) (hk : 0 < K) : score K u r ≤ price K u := by
  apply le_of_mul_le_mul_left _ hk
  unfold price score
  linarith only [DiscreteRadius.best u K r hk]

/--
id: F4862
from: [I0694, F4861, E04895]
keywords: [symmetric product, pointwise diagonal charge, signed lower bound, arbitrary digit]

The two signs use the direction difference and direction sum
respectively. Each calls the same one-dimensional conjugate.
-/
theorem cross (K h u k w : ℤ) (hk : 0 < K) :
    2*|pair K h u k w| ≤ cost K (price K) h u+cost K (price K) k w := by
  have a := best K u (k-h) hk
  have b := best K w (h-k) hk
  have c := best K u (-(h+k)) hk
  have d := best K w (-(h+k)) hk
  unfold score at a b c d
  rw [← abs_of_pos (by decide : (0:ℤ)<2),← abs_mul,abs_le]
  unfold pair cost v
  constructor
  · linarith only [c,d]
  · linarith only [a,b]

/--
id: F4863
from: [I0694, F4861, F4862, E04895, E04896]
keywords: [pointwise minimality, one-word correction, restricted alphabet, symmetric Gram]

A correction works on a given alphabet exactly when it dominates
the price there. Necessity needs one repeated digit, no opposite
digit and no symmetry assumption on the proposed correction.
-/
theorem exactPrice (K : ℤ) (hk : 0 < K) (P : ℤ → Prop) (f : ℤ → ℤ) :
    (∀ h u k w, P u → P w → 2*|pair K h u k w| ≤ cost K f h u+cost K f k w) ↔
    ∀ u, P u → price K u ≤ f u := by
  constructor
  · intro test u hu
    have e := test (-(rn u K)) u 0 u hu hu
    have le := neg_le_abs (pair K (-(rn u K)) u 0 u)
    simp only [pair,cost,v] at e le
    unfold price score
    linarith only [e,le]
  · intro bd h u k w hu hw
    have c := cross K h u k w hk
    unfold cost at c ⊢
    linarith only [c,bd u hu,bd w hw]

/--
id: F4864
from: [I0691, I0694, F4844, F4861, E04894, E04895]
keywords: [unit distance, closed high alphabet, absolute hinge, zero correction]

In the full closed high alphabet the price vanishes through half
the factor and is linear in the excess beyond that point.
-/
theorem hinge (K u : ℤ) (hk : 0 < K) (hu : |u| ≤ K) :
    price K u=max 0 (2*|u|-K) := by
  have a := best K u 0 hk
  have b := best K u 1 hk
  have c := best K u (-1) hk
  unfold score at a b c
  have cell := abs_le.mp (CoarseAuthor.half u K (rn u K) hk rfl)
  have lim := abs_le.mp hu
  have bl : -1 ≤ rn u K := by
    by_contra! no
    have be := mul_le_mul_of_nonneg_left (show rn u K ≤ -2 by omega) hk.le
    linarith only [be,cell.2,lim.1,hk]
  have br : rn u K ≤ 1 := by
    by_contra! no
    have be := mul_le_mul_of_nonneg_left (show 2 ≤ rn u K by omega) hk.le
    linarith only [be,cell.1,lim.2,hk]
  have e : rn u K = -1 ∨ rn u K=0 ∨ rn u K=1 := by omega
  apply le_antisymm
  · unfold price score
    have lo := le_max_left (0:ℤ) (2*|u|-K)
    have hi := le_max_right (0:ℤ) (2*|u|-K)
    rcases e with e|e|e <;> rw [e] <;> linarith only [lo,hi,le_abs_self u,neg_le_abs u]
  · apply max_le (by linarith only [a])
    rcases le_total 0 u with pos|neg
    · rw [abs_of_nonneg pos]
      linarith only [b]
    · rw [abs_of_nonpos neg]
      linarith only [c]

/--
id: F4865
from: [I0694, F4862, E04894]
keywords: [nonnegative cost, arbitrary subset, diagonal terms]

The corrected diagonal is nonnegative even when the digit
alphabet extends beyond K and the raw diagonal can be negative.
-/
theorem nonneg (K h u : ℤ) (hk : 0 < K) : 0 ≤ cost K (price K) h u := by
  have a := cross K h u h u hk
  linarith only [a,abs_nonneg (pair K h u h u)]

end Akita.SymmetricPrice
