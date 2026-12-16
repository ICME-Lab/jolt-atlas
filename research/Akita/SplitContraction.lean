import Akita.Limbs
import Akita.ShortRebuild

/-! I0455. Two centered 32-bit halves in the public reader.
Apply separately to each ground field coordinate. -/
namespace Akita.SplitContraction
open Finset
variable {I : Type*}

def p : ℤ := 2^64-59
def bias : ℤ := 2^63+2^31
def pack (x : ℤ) := if x+bias < 2^64 then x+bias else x+bias-p
def lo (k : ℤ) := k%2^32-2^31
def hi (k : ℤ) := k/2^32-2^31
def lower (a b : ℤ) := a+59*(b/2^32)
def upper (b : ℤ) := 2^32*(b%2^32)

/--
id: F3103
from: [I0455, F0260, F0261, E03208]
keywords: [centered limbs, overflow adjustment, signed 32-bit, delayed reduction]

The overflow correction is 59 exactly when the biased addition
wraps. Both limbs are signed and their lift differs by a known multiple. -/
theorem split (x : ℤ) (h : 0 ≤ x ∧ x < p) :
    0 ≤ pack x ∧ pack x < 2^64 ∧
    pack x = (x+bias)%2^64 + (if x+bias < 2^64 then 0 else 59) ∧
    lo (pack x)+2^32*hi (pack x) = x-p*(if x+bias < 2^64 then 0 else 1) := by
  unfold lo hi pack
  unfold p at *
  unfold bias
  split <;> omega

/--
id: F3104
from: [I0455, F0262, F3103, E03208]
keywords: [two halves, int32, signed challenge, digit bound]

The lower endpoint is included in both machine ranges. -/
theorem small (x : ℤ) (h : 0 ≤ x ∧ x < p) :
    -(2^31) ≤ lo (pack x) ∧ lo (pack x) < 2^31 ∧
    -(2^31) ≤ hi (pack x) ∧ hi (pack x) < 2^31 := by
  obtain ⟨a,b,_⟩ := split x h
  unfold lo hi
  omega

/--
id: F3105
from: [I0455, F0263, F1293, F3104, E03208]
keywords: [signed accumulator, int64, int16, partial dot, arbitrary order]

A partial sum on any subset, in any order, respects the same
absolute cap. No registration-time L1 condition is needed. -/
theorem partialDot (s : Finset I) (w a : I → ℤ) (n : s.card ≤ 65536)
    (hw : ∀ i ∈ s, |w i| ≤ 32768) (ha : ∀ i ∈ s, |a i| ≤ 2^31) :
    |∑ i ∈ s, w i*a i| ≤ 2^62 := by
  calc
    _ ≤ ∑ i ∈ s, |w i*a i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ)*2^31 := by
      apply sum_le_sum
      intro i h
      rw [abs_mul]
      exact mul_le_mul (hw i h) (ha i h) (abs_nonneg _) (by decide)
    _ ≤ _ := by simp only [sum_const,nsmul_eq_mul]; omega

/--
id: F3106
from: [I0455, F0265, F1295, F3105, E03208]
keywords: [carry, signed floor, canonical high word, pseudo-Mersenne]

The low half with its signed carry is a valid signed 64-bit value.
The shifted high residue is already canonical. -/
theorem bounds (a b : ℤ) (ha : |a| ≤ 2^62) (hb : |b| ≤ 2^62) :
    |lower a b| < 2^63 ∧ 0 ≤ upper b ∧ upper b < p := by
  unfold lower upper p
  rw [abs_le] at ha hb
  rw [abs_lt]
  omega

/--
id: F3107
from: [I0455, F0265, F1296, F3106, E03208]
keywords: [signed carry, reconstruction, pseudo-Mersenne reduction]

The two signed partial sums can be assembled before the final
field addition with a single high carry. -/
theorem restore (a b : ℤ) :
    a + 2^32*b = lower a b + upper b + p*(b/2^32) := by
  unfold lower upper p
  omega

/--
id: F3108
from: [I0455, F0264, F1292, F3103, F3107, E03208]
keywords: [Akita, signed contraction, extension component, exact reader]

The pair of final addends represents the complete original dot
including all contributions with negative lifts. -/
theorem contraction (s : Finset I) (w x : I → ℤ)
    (hx : ∀ i ∈ s, 0 ≤ x i ∧ x i < p) :
    let a := ∑ i ∈ s, w i * lo (pack (x i))
    let b := ∑ i ∈ s, w i * hi (pack (x i))
    (∑ i ∈ s, w i*x i) % p = (lower a b + upper b) % p := by
  intro a b
  let z := ∑ i ∈ s, w i * (if x i+bias < 2^64 then (0:ℤ) else 1)
  have eq : (∑ i ∈ s, w i*x i) = a+2^32*b+p*z := by
    unfold a b z
    simp only [mul_sum,← sum_add_distrib]
    apply sum_congr rfl
    intro i h
    linear_combination -(w i) * (split _ (hx i h)).2.2.2
  rw [eq,restore]
  unfold p
  omega

end Akita.SplitContraction
