import Akita.AxisCouplings

/-! I0332. Twice the scalar cost admits explicit integer potentials
tight on the sorted population. Sparse knots still give an upper bound. -/
namespace Akita.SortedAxes
open Finset

def f (x y : ℕ → ℤ) : ℕ → ℤ
  | 0 => 0
  | n+1 => f x y n + (x (n+1)-x n)*(y n+y (n+1))
def g (x y : ℕ → ℤ) (n : ℕ) := 2*x n*y n - f x y n

/--
id: F2335
from: [I0332, E02559]
keywords: [discrete potential, monotone slopes, integer costs, sorted matching]

The secant between any two ordered positions lies between
the two endpoint slopes, including zero-width intervals.
-/
theorem secant {x y : ℕ → ℤ} (hx : Monotone x) (hy : Monotone y)
    {i j : ℕ} (h : i ≤ j) :
    2*(x j-x i)*y i ≤ f x y j-f x y i ∧
      f x y j-f x y i ≤ 2*(x j-x i)*y j := by
  induction j,h using Nat.le_induction with
  | base => simp
  | succ j hij ih =>
    rw [f]
    have dx := sub_nonneg.mpr (hx (Nat.le_succ j))
    have dy := sub_nonneg.mpr (hy (Nat.le_succ j))
    have old := sub_nonneg.mpr (hx hij)
    have past := sub_nonneg.mpr (hy hij)
    constructor
    · linarith [ih.1,mul_nonneg dx dy,mul_nonneg dx past]
    · linarith [ih.2,mul_nonneg dx dy,mul_nonneg old dy]

/--
id: F2336
from: [I0332, F2335, F2321, E02559]
keywords: [integer potentials, rearrangement, upper bound, channel values]

Every mismatched pair is bounded even for signed integer inputs.
-/
theorem bound {x y : ℕ → ℤ} (hx : Monotone x) (hy : Monotone y) (i j : ℕ) :
    2*x i*y j ≤ f x y i+g x y j := by
  unfold g
  rcases le_total i j with h | h
  · linarith [(secant hx hy h).2]
  · linarith [(secant hx hy h).1]

/--
id: F2337
from: [I0332, F2336, E02559]
keywords: [ties, repeated scalar, single valued, discrete conjugate]

Ties in either ordered list give the same potential on that axis.
-/
theorem ties {x y : ℕ → ℤ} (hx : Monotone x) (hy : Monotone y) (i j : ℕ) :
    (x i=x j → f x y i=f x y j) ∧ (y i=y j → g x y i=g x y j) := by
  have a := bound hx hy i j
  have b := bound hx hy j i
  have ai : f x y i+g x y i=2*x i*y i := by unfold g; ring
  have aj : f x y j+g x y j=2*x j*y j := by unfold g; ring
  constructor
  · intro h
    rw [h] at a ai
    linarith
  · intro h
    rw [h] at b ai
    linarith

/--
id: F2338
from: [I0332, F2336, F2324, E02558, E02559]
keywords: [sum optimality, matched charges, cost lower bound, scalar certificate]

Every other valid upper bound pays at least this sum on the
two complete lists. This need not maximize the number of omissions.
-/
theorem total (x y F G : ℕ → ℤ) (s : Finset ℕ)
    (h : ∀ i ∈ s, ∀ j ∈ s, 2*x i*y j ≤ F i+G j) :
    (∑ i ∈ s, f x y i)+(∑ i ∈ s, g x y i) ≤ (∑ i ∈ s, F i)+∑ i ∈ s, G i := by
  rw [← sum_add_distrib,← sum_add_distrib]
  exact sum_le_sum fun i hi => by unfold g; linarith [h i hi i hi]

def line (x y : ℕ → ℤ) (i : ℕ) (z : ℤ) :=
  f x y i+(z-x i)*(y i+y (i+1))

/--
id: F2339
from: [I0332, E02559]
keywords: [sparse knots, interpolation, unseen symbols, convex upper bound]

A key potential valid at both endpoints works on every intermediate
integer with no division, even on an interval of width zero.
-/
theorem segment (x y : ℕ → ℤ) (i : ℕ) {z v G : ℤ} (lo : x i ≤ z)
    (hi : z ≤ x (i+1)) (a : 2*x i*v ≤ f x y i+G)
    (b : 2*x (i+1)*v ≤ f x y (i+1)+G) : 2*z*v ≤ line x y i z+G := by
  unfold line
  rcases le_total (2*v) (y i+y (i+1)) with h | h
  · linarith [mul_nonneg (sub_nonneg.mpr lo) (sub_nonneg.mpr h)]
  · rw [f] at b
    linarith [mul_nonneg (sub_nonneg.mpr hi) (sub_nonneg.mpr h)]

/--
id: F2340
from: [I0332, F2335, E02559]
keywords: [integer lift, scale two, channel range, bounded coefficients]

These bounds do not grow with the number of knots.
-/
theorem width {x y : ℕ → ℤ} (hx : Monotone x) (hy : Monotone y)
    {X Y : ℤ} (bx : ∀ i, |x i| ≤ X) (byy : ∀ i, |y i| ≤ Y) (i : ℕ) :
    |f x y i| ≤ 4*X*Y ∧ |g x y i| ≤ 6*X*Y := by
  have p : ∀ a b, |x a*y b| ≤ X*Y := by
    intro a b
    rw [abs_mul]
    exact mul_le_mul (bx a) (byy b) (abs_nonneg _) ((abs_nonneg _).trans (bx a))
  obtain ⟨lo,hi⟩ := secant hx hy (Nat.zero_le i)
  rw [f] at lo hi
  have bf : |f x y i| ≤ 4*X*Y := by
    rw [abs_le]
    have p1 := abs_le.mp (p i 0)
    have p2 := abs_le.mp (p 0 0)
    have p3 := abs_le.mp (p i i)
    have p4 := abs_le.mp (p 0 i)
    constructor <;> linarith
  refine ⟨bf,?_⟩
  unfold g
  rw [abs_le]
  have p3 := abs_le.mp (p i i)
  have h := abs_le.mp bf
  constructor <;> linarith

/--
id: F2341
from: [I0332, F2340, F2320, E02559]
keywords: [prime64, Q10, Walsh pair, slack bound, coefficient height]

For 128 signed channels, including the doubled sizes after a
two-coordinate rotation, the proposed axis and slack limits
leave room for the deterministic lift in the Akita characteristic.
-/
theorem room :
    let M : ℤ := 2^24
    let A := 4*(2^53+2^30)+128*4*M*M
    let B := 128*6*M*M
    A < 2^58 ∧ B < 2^58 ∧ 2^58+2^59+2^58 < (18446744073709551557 : ℤ) := by
  decide

/--
id: F2342
from: [I0332, F2321, E02558]
keywords: [staircase, nested rectangles, public labels, zero mask]

Two axis labels suffice for all ordered comparisons. They can
be rounded outwards to a public ladder without affecting soundness.
-/
theorem staircase {r s a b m t z C : ℤ} (pos : 0 < C)
    (score : C*z ≤ r+s) (left : a ≤ C*(m-t)-r) (right : s ≤ b)
    (off : b ≤ a) : t ≤ m-z := by
  have h : C*z ≤ C*(m-t) := by linarith
  have := le_of_mul_le_mul_left h pos
  omega

end Akita.SortedAxes
