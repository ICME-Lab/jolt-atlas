import Akita.ExactAttention

/-! Preserve activations as small integers until the evaluation point
is known. Project directly, without a matrix of extension elements. -/
namespace Akita.Retained
open Finset
variable {I : Type*}

def high (x : ℤ) := (x+32768)/65536
def low (x : ℤ) := x - 65536*high x

/--
id: F0624
from: [I0141]
keywords: [retained activations, linear projection, 24-bit split]

A signed 24-bit activation has a centered low word and a high part in the closed interval from minus to plus 128.
-/
theorem split (x : ℤ) (h : -8388608 ≤ x ∧ x < 8388608) :
    -32768 ≤ low x ∧ low x < 32768 ∧
    -128 ≤ high x ∧ high x ≤ 128 ∧
    x = low x + 65536*high x := by
  unfold low high
  omega

/--
id: F0625
from: [I0141, F0624]
keywords: [retained activations, linear projection, high correction endpoints]

The high part can reach both endpoints, which precludes storing every high part in a signed byte.
-/
theorem edge :
    high 8388607 = 128 ∧ high (-8388608) = -128 ∧ low 8388607 = -1 := by decide

/--
id: F0626
from: [I0141, F0624]
keywords: [retained activations, linear projection, packed address]

Adding 128 to the correction and storing it together with the within-matrix index fits in thirty bits and is injectively decodable.
-/
theorem address (i : ℕ) (x : ℤ) (hi : i < 2097152)
    (h : -8388608 ≤ x ∧ x < 8388608) :
    let w := 512*i + (high x + 128).toNat
    w < 1073741824 ∧ w / 512 = i ∧ (w%512:ℕ) - (128:ℤ) = high x := by
  have := split x h
  dsimp only
  omega

/--
id: F0627
from: [I0141, F0479, F0624]
keywords: [retained activations, linear projection, partial sum]

Every partial product sum of a centered low word with one unsigned challenge limb fits in a signed 64-bit lane.
-/
theorem lane (s : Finset I) (n : s.card ≤ 1024) (x r : I → ℤ)
    (hx : ∀ i ∈ s, -8388608 ≤ x i ∧ x i < 8388608)
    (hr : ∀ i ∈ s, 0 ≤ r i ∧ r i < 4294967296) :
    |∑ i ∈ s, low (x i) * r i| ≤ 144115188042301440 := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _ ∈ s, (32768:ℤ)*4294967295 := by
      refine sum_le_sum fun i hi => ?_
      obtain ⟨l,u,_⟩ := split (x i) (hx i hi)
      rw [abs_mul,abs_of_nonneg (hr i hi).1]
      exact mul_le_mul (abs_le.mpr ⟨l,le_of_lt u⟩) (by have := hr i hi; omega)
        (hr i hi).1 (by decide)
    _ ≤ _ := by rw [sum_const,nsmul_eq_mul]; omega

/--
id: F0628
from: [I0141, F0627]
keywords: [retained activations, linear projection, 128-bit accumulator]

Two signed lane sums may be recombined in a signed 128-bit word before reducing modulo the field.
-/
theorem recombine (a b : ℤ) (ha : |a| ≤ 144115188042301440)
    (hb : |b| ≤ 144115188042301440) :
    |a| < 2^63 ∧ |b| < 2^63 ∧ |a+4294967296*b| < 2^127 := by
  rw [abs_le] at ha hb
  rw [abs_lt,abs_lt,abs_lt]
  norm_num
  omega

/--
id: F0629
from: [I0141, F0624]
keywords: [retained activations, linear projection, sparse correction]

The original dot product is the pair of low limb sums and a sparse sum over just the high corrections.
-/
theorem project (s : Finset I) (x r : I → ℤ) :
    ∑ i ∈ s, x i * r i =
    (∑ i ∈ s, low (x i) * (r i % 4294967296)) +
    4294967296 * (∑ i ∈ s, low (x i) * (r i / 4294967296)) +
    65536 * ∑ i ∈ s with high (x i) ≠ 0, high (x i)*r i := by
  rw [sum_filter,mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have e : r i%4294967296 = r i - 4294967296*(r i/4294967296) := by omega
  rw [e,low]
  split
  · ring
  · rename_i bad
    rw [not_not.mp bad]
    ring

/--
id: F0630
from: [I0141, F0624]
keywords: [retained activations, linear projection, field reduction]

High corrections may be applied after reduction against the actual extension-field coefficients.
-/
theorem field {F : Type*} [Field F] (s : Finset I) (x : I → ℤ) (r : I → F) :
    ∑ i ∈ s, (x i : F) * r i =
      (∑ i ∈ s, (low (x i) : F) * r i) +
      65536 * ∑ i ∈ s with high (x i) ≠ 0, (high (x i) : F) * r i := by
  rw [sum_filter,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  split
  · unfold low
    push_cast
    ring
  · rename_i bad
    rw [low,not_not.mp bad]
    simp

/--
id: F0631
from: [I0141]
keywords: [retained activations, linear projection, dense fallback]

The strict switch to dense signed words controls payload independently of the data distribution.
-/
theorem bytes (n t : ℕ) :
    2*n+4*t < 4*n ↔ 2*t < n := by omega

/--
id: F0632
from: [I0141]
keywords: [retained activations, linear projection, attention cost]

Counts at 1024 positions for causal QK and the dense low words of the two retention choices.
-/
theorem sizes :
    28*16*(1024*1025/2)*128=(30094131200:ℕ) ∧
    28*1024*2048*2=(117440512:ℕ) ∧
    28*1024*4096*2=(234881024:ℕ) := by decide

end Akita.Retained
