import Akita.SortedAxes

/-! I0333. Exact comparisons for the population screen. -/
namespace Akita.AxisScreen
open Finset
variable {A : Type*}

/--
id: F2343
from: [I0333, F2321, E02562]
keywords: [translated quadratic, score upper bound, cheap axis certificate]

The translated quadratic has a separable upper bound with an exact
nonnegative remainder, for every integer translation.
-/
theorem quadratic (q k z : ℤ) :
    2*(q^2-2*q*z)+2*(k+z)^2-4*q*k = 2*(q-k-z)^2 ∧
    4*q*k ≤ 2*(q^2-2*q*z)+2*(k+z)^2 := by
  constructor
  · ring
  · nlinarith [sq_nonneg (q-k-z)]

def price (s : Finset A) (q k : A → ℤ) (z : ℤ) :=
  ∑ i ∈ s, (2*((q i)^2-2*q i*z)+2*(k i+z)^2)

/--
id: F2344
from: [I0333, F2343, E02562]
keywords: [mean shift, integer optimum, translated norm, population charge]

Rounding the difference of the means to a nearest integer yields
a least total translated quadratic charge, including both possible ties.
-/
theorem mean (s : Finset A) (q k : A → ℤ) (z w : ℤ)
    (nearest : |2*((∑ i ∈ s, (q i-k i))-(s.card:ℤ)*z)| ≤ (s.card:ℤ)) :
    price s q k z ≤ price s q k w := by
  have diff : price s q k w-price s q k z =
      2*(w-z)*((s.card:ℤ)*(w-z) - 2*((∑ i ∈ s, (q i-k i))-(s.card:ℤ)*z)) := by
    unfold price
    rw [← sum_sub_distrib]
    calc
      _ = ∑ i ∈ s, (2*(w-z)*(w+z)-4*(w-z)*(q i-k i)) :=
        sum_congr rfl fun _ _ => by ring
      _ = _ := by rw [sum_sub_distrib,sum_const,nsmul_eq_mul,← mul_sum]; ring
  apply sub_nonneg.mp
  rw [diff]
  have hn := abs_le.mp nearest
  rcases lt_trichotomy w z with lt | eq | gt
  · apply mul_nonneg_of_nonpos_of_nonpos (by omega)
    have := mul_le_mul_of_nonneg_left (show w-z ≤ -1 by omega)
      (show 0 ≤ (s.card:ℤ) by positivity)
    linarith
  · simp [eq]
  · apply mul_nonneg (by omega)
    have := mul_le_mul_of_nonneg_left (show 1 ≤ w-z by omega)
      (show 0 ≤ (s.card:ℤ) by positivity)
    linarith

/--
id: F2345
from: [I0333, F2326, F2338, E02561]
keywords: [basis selection, independent pairs, additive cost, population minimum]

Choosing the cheaper charge locally minimizes the sum over
all combinations of the two bases on disjoint channel pairs.
-/
theorem best (s : Finset A) (a b : A → ℤ) (choice : A → Bool) :
    ∑ i ∈ s, min (a i) (b i) ≤ ∑ i ∈ s, if choice i then a i else b i := by
  apply sum_le_sum
  intro i _
  split
  · exact min_le_left _ _
  · exact min_le_right _ _

/--
id: F2346
from: [I0333, F2342, E02562]
keywords: [outward rounding, score grid, nested mask, false omissions]

A key rounded up and a query rounded down to the same positive
grid can only remove valid comparisons from the exact skip mask.
-/
theorem grid (a b o d : ℤ) (hd : 0 < d)
    (skip : -((o-b)/d) ≤ (a-o)/d) : b ≤ a := by
  have lo := Int.ediv_mul_le (o-b) (ne_of_gt hd)
  have hi := Int.ediv_mul_le (a-o) (ne_of_gt hd)
  linarith [mul_le_mul_of_nonneg_right skip hd.le]

end Akita.AxisScreen
