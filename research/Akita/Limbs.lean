import Akita.FixedKeys

/-! Keep the weight in Q10. Convert the *challenge* to balanced
16-bit limbs. Signed 32-bit products and partial sums are safe under
a registration-time condition, independent of the challenge. -/

namespace Akita.Limbs
open Finset

def p : ℤ := 2^64 - 59
def bias : ℤ := 0x8000800080008000
def encoded (x : ℤ) := if x + bias < 2^64 then x+bias else x+bias-p
def digit (x : ℤ) := x%65536-32768
def read (a b c d : ℤ) := a+65536*(b+65536*(c+65536*d))

/--
id: F0260
from: [I0100, F0249]
keywords: [integer limbs, dot product, overflow correction]

Unsigned overflow of the biased word needs the correction 59.
The corrected word stays within 64 bits.
-/
theorem fits (x : ℤ) (lo : 0 ≤ x) (hi : x < p) :
    0 ≤ encoded x ∧ encoded x < 2^64 ∧
    encoded x = (x+bias)%2^64 + (if x+bias < 2^64 then 0 else 59) := by
  unfold encoded
  unfold p at *
  unfold bias
  split <;> omega

/--
id: F0261
from: [I0100, F0260]
keywords: [integer limbs, dot product, signed decoding]

No per-column offset is needed, including when the top bit
of the field representative is set.
-/
theorem decode (x : ℤ) (lo : 0 ≤ x) (hi : x < p) :
    let y := encoded x
    read (digit y) (digit (y/65536)) (digit (y/2^32)) (digit (y/2^48)) % p = x := by
  have ⟨l,h,_⟩ := fits x lo hi
  have eq (y : ℤ) (yl : 0 ≤ y) (yh : y < 2^64) :
      read (digit y) (digit (y/65536)) (digit (y/2^32)) (digit (y/2^48)) = y-bias := by
    unfold read digit bias
    omega
  dsimp only
  rw [eq _ l h]
  unfold encoded
  unfold p at *
  split <;> omega

/--
id: F0262
from: [I0100, F0261]
keywords: [integer limbs, dot product, digit bound]

All four signed digits obey a common bound, independent of the
prime, the challenge distribution and the choice of limb.
-/
theorem small (x : ℤ) : |digit x| ≤ 32768 := by
  rw [abs_le]
  unfold digit
  omega

variable {I : Type*}

/--
id: F0263
from: [I0100, F0262]
keywords: [integer limbs, dot product, partial sums]

This applies to every partial sum and arbitrary sign patterns.
The only condition on the weights is a local absolute sum.
-/
theorem safe (s t : Finset I) (sub : s ⊆ t) (w x : I → ℤ)
    (bound : ∑ i ∈ t, |w i| ≤ 65535) :
    |∑ i ∈ s, w i * digit (x i)| < 2^31 := by
  calc
    _ ≤ ∑ i ∈ s, |w i * digit (x i)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, |w i| * 32768 := by
      refine sum_le_sum fun i _ => ?_
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (small _) (abs_nonneg _)
    _ = (∑ i ∈ s, |w i|)*32768 := by rw [sum_mul]
    _ ≤ 65535*32768 := by
      exact mul_le_mul_of_nonneg_right ((sum_le_sum_of_subset_of_nonneg sub
        (fun _ _ _ => abs_nonneg _)).trans bound) (by norm_num)
    _ < _ := by norm_num

/--
id: F0264
from: [I0100, F0247, F0261]
keywords: [integer limbs, dot product, delayed reduction]

Fold all four accumulators only once, at the end of the dot.
The same identity applies separately to both extension components.
-/
theorem dot (s : Finset I) (w a b c d : I → ℤ) :
    (∑ i ∈ s, w i * read (a i) (b i) (c i) (d i)) =
    read (∑ i ∈ s, w i * a i) (∑ i ∈ s, w i * b i)
      (∑ i ∈ s, w i * c i) (∑ i ∈ s, w i * d i) := by
  unfold read
  simp only [mul_sum,←sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0265
from: [I0100, F0264]
keywords: [integer limbs, dot product, 32-bit halves]

Reassemble the two 32-bit halves including a signed carry and
one pseudo-Mersenne correction after the complete contraction.
-/
theorem reduce (a b c d : ℤ) :
    let l := a+65536*b
    let h := c+65536*d+l/2^32
    read a b c d = l%2^32 + 2^32*(h%2^32) + 59*(h/2^32) + p*(h/2^32) := by
  unfold read p
  dsimp only
  omega

/--
id: F0266
from: [I0100, F0263]
keywords: [integer limbs, dot product, Q10 overflow]

The Q10 range alone does not suffice to justify one i32 partial
per full tile. The lower endpoints already overflow at 32 rows.
-/
theorem counter :
    (32:ℤ)*(-2048)*(-32768) = 2^31 ∧
    (65535:ℤ)*32768 < 2^31 ∧ (65536:ℤ)*32768 = 2^31 := by norm_num

end Akita.Limbs
