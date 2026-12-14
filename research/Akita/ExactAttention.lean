import Akita.Panels
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-! Exact integer attention. The exponential table, the input range after rotation
and the maximum over the causal prefix are part of the hypotheses. -/
namespace Akita.ExactAttention
open Finset
variable {ι : Type*}

def weight (e : ℕ → ℤ) (m s : ℤ) : ℤ :=
  e (min 4095 ((m - s).toNat / 1048576))

/--
id: F0475
from: [I0125]
keywords: [exact attention, integer arithmetic, exponential lookup, zero suffix]

The registered zero suffix gives an exact distance threshold in raw score units.
-/
theorem live (e : ℕ → ℤ) (e0 : ∀ i < 4096, e i = 0 ↔ 63 ≤ i)
    (m s : ℤ) : weight e m s = 0 ↔ 63 * 1048576 ≤ m - s := by
  unfold weight
  rw [e0 _ (by omega)]
  omega

/--
id: F0476
from: [I0125, F0475]
keywords: [exact attention, integer arithmetic, sparse value products]

Removing weights outside the live interval preserves the sum for each V channel.
-/
theorem sparseSum (e : ℕ → ℤ) (e0 : ∀ i < 4096, e i = 0 ↔ 63 ≤ i)
    (m : ℤ) (s v : ι → ℤ) (a : Finset ι) :
    ∑ j ∈ a, weight e m (s j) * v j =
      ∑ j ∈ a with m - s j < 63 * 1048576, weight e m (s j) * v j := by
  rw [sum_filter]
  refine sum_congr rfl fun i _ => ?_
  split
  · rfl
  · rename_i h
    rw [(live e e0 _ _).mpr (not_lt.mp h), zero_mul]

/--
id: F0477
from: [I0125]
keywords: [exact attention, integer arithmetic, denominator lower bound]

An attained causal maximum contributes at least 127 to the denominator.
-/
theorem denominator (e : ℕ → ℤ) (hn : ∀ i < 4096, 0 ≤ e i)
    (head : e 0 = 127) (m : ℤ) (s : ι → ℤ) (a : Finset ι)
    (j : ι) (hj : j ∈ a) (hit : s j = m) :
    127 ≤ ∑ i ∈ a, weight e m (s i) := by
  have peak : weight e m (s j) = 127 := by simp [weight, hit, head]
  rw [← peak]
  exact single_le_sum (f := fun i => weight e m (s i)) (fun _ _ => hn _ (by omega)) hj

/--
id: F0478
from: [I0125, F0475]
keywords: [exact attention, integer arithmetic, rescaling counterexample]

A one-unit increase in the maximum cannot be applied to rounded weights alone.
-/
theorem cannotRescale (e : ℕ → ℤ) (a : e 0 = 127) (b : e 1 = 117) :
    ¬ ∃ f : ℤ → ℤ, ∀ s : ℤ, s ≤ 0 → f (weight e 0 s) = weight e 1 s := by
  rintro ⟨f, hf⟩
  have p := hf 0 (by decide)
  have q := hf (-1048575) (by decide)
  change f (e 0) = e 0 at p
  change f (e 0) = e 1 at q
  omega

/--
id: F0479
from: [I0125]
keywords: [exact attention, integer arithmetic, score magnitude bound]

A coordinatewise key bound controls every partial dot product of this query.
-/
theorem scoreCap (a t : Finset ι) (sub : t ⊆ a)
    (x y cap : ι → ℤ) (h : ∀ i ∈ a, |y i| ≤ cap i) :
    |∑ i ∈ t, x i * y i| ≤ ∑ i ∈ a, |x i| * cap i := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  refine (sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => abs_nonneg _)).trans ?_
  refine sum_le_sum fun i hi => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) (abs_nonneg _)

/--
id: F0480
from: [I0125, F0479]
keywords: [exact attention, integer arithmetic, signed accumulator]

A successful cap test protects arbitrary partial sums in a signed 32-bit dot product.
-/
theorem signedScore (a t : Finset ι) (sub : t ⊆ a)
    (x y cap : ι → ℤ) (h : ∀ i ∈ a, |y i| ≤ cap i)
    (small : ∑ i ∈ a, |x i| * cap i < 2147483648) :
    -2147483648 < ∑ i ∈ t, x i * y i ∧ ∑ i ∈ t, x i * y i < 2147483648 :=
  abs_lt.mp ((scoreCap a t sub x y cap h).trans_lt small)

/--
id: F0481
from: [I0125, F0479]
keywords: [exact attention, integer arithmetic, numerator bound]

The denominator times a bound on absolute V controls every partial numerator.
-/
theorem numeratorCap (a t : Finset ι) (sub : t ⊆ a)
    (w v : ι → ℤ) (b : ℤ) (hn : ∀ i ∈ a, 0 ≤ w i) (hv : ∀ i ∈ a, |v i| ≤ b) :
    |∑ i ∈ t, w i * v i| ≤ (∑ i ∈ a, w i) * b := by
  refine (scoreCap a t sub w v (fun _ => b) hv).trans ?_
  rw [sum_mul]
  exact le_of_eq (sum_congr rfl fun i hi => by rw [abs_of_nonneg (hn i hi)])

/--
id: F0482
from: [I0125]
keywords: [exact attention, integer arithmetic, split score]

A wide sum of lane contributions can be reconstructed from high and low sums.
-/
theorem splitScore (a : Finset ι) (parts : ι → ℤ) :
    (∑ i ∈ a, parts i / 33554432) * 33554432 + ∑ i ∈ a, parts i % 33554432 =
      ∑ i ∈ a, parts i := by
  rw [sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by omega

/--
id: F0483
from: [I0125, F0482]
keywords: [exact attention, integer arithmetic, 32-lane reduction]

A 32-lane reduction of four signed 24-bit products per lane fits two signed 32-bit sums.
-/
theorem laneBounds (a : Finset ι) (n : a.card ≤ 32) (p : ι → ℤ)
    (h : ∀ i ∈ a, |p i| ≤ 281474976710656) :
    |∑ i ∈ a, p i / 33554432| < 2147483648 ∧ |∑ i ∈ a, p i % 33554432| < 2147483648 := by
  have n' : (a.card : ℤ) ≤ 32 := by exact_mod_cast n
  have aux : ∀ f : ι → ℤ, (∀ i ∈ a, |f i| ≤ 33554431) → |∑ i ∈ a, f i| < 2147483648 := by
    intro f hf
    refine (abs_sum_le_sum_abs _ _).trans_lt ((sum_le_sum hf).trans_lt ?_)
    rw [sum_const, nsmul_eq_mul]
    omega
  constructor
  · apply aux
    intro i hi
    have := abs_le.mp (h i hi)
    apply abs_le.mpr
    omega
  · apply aux
    intro i _
    apply abs_le.mpr
    omega

/--
id: F0484
from: [I0125]
keywords: [exact attention, integer arithmetic, floor division]

Floor division with a positive divisor can use a division on nonnegative operands.
-/
theorem exactFloor (n d : ℤ) (hd : 0 < d) :
    n / d = if n < 0 then - ((-n + (d - 1)) / d) else n / d := by
  split
  · have a := Int.mul_ediv_add_emod n d
    have b := Int.emod_nonneg n (ne_of_gt hd)
    have c := Int.emod_lt_of_pos n hd
    have q : (-n + (d - 1)) / d = -(n / d) := by
      apply le_antisymm
      · apply Int.le_of_lt_add_one
        rw [Int.ediv_lt_iff_lt_mul hd]
        nlinarith
      · rw [Int.le_ediv_iff_mul_le hd]
        nlinarith
    rw [q, neg_neg]
  · rfl

/--
id: F0485
from: [I0125, F0481, F0483, F0484]
keywords: [exact attention, integer arithmetic, wide arithmetic]

The concrete head, row and table parameters fit signed wide arithmetic, including rounding.
-/
theorem wideBounds :
    (128 : ℤ) * 8388608 ^ 2 = 2^53 ∧ 2 * (2:ℤ)^53 < 2^63 ∧
    4 * (8388608:ℤ)^2 = 281474976710656 ∧
    (1024:ℤ) * 127 < 2^17 ∧
    (2:ℤ) * (1024 * 127 * 8388608) + 3 * (1024 * 127) < 2^63 := by
  decide

end Akita.ExactAttention
