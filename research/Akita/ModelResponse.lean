import Akita.Signs
import Akita.SingleRoot

/-! Honest first response, with the source and unsigned positions fixed.
The same signs are used by every output. -/
namespace Akita.ModelResponse
open Finset Real
set_option exponentiation.threshold 512
variable {I J : Type*}

/--
id: F1571
from: [I0231, E01937]
keywords: [signed decomposition, Prime64Offset59, binary64, balanced limb]

Both words of a centered base-field element have magnitude at most
two to the power 31. The high word can attain the positive endpoint.
-/
theorem split (x : ℤ) (h : |x| ≤ 2^63 - 30) :
    let hi := (x+2^31)/2^32
    let lo := x-hi*2^32
    |hi| ≤ 2^31 ∧ -(2^31) ≤ lo ∧ lo < 2^31 ∧ x = lo + hi*2^32 := by
  rw [abs_le] at h
  dsimp
  rw [abs_le]
  omega

/--
id: F1572
from: [I0231, F1571]
keywords: [weighted dot product, signed 13-bit coefficient, binary64, exact partial sum]

Even the sum of magnitudes of all products fits below 2^53.
The numerical guarantee applies to ordinary binary64 dot products.
-/
theorem limb (s : Finset I) (a w : I → ℤ) (n : s.card ≤ 1024)
    (ha : ∀ i ∈ s, |a i| ≤ 2^31) (hw : ∀ i ∈ s, |w i| ≤ 4095) :
    |∑ i ∈ s, a i*w i| ≤ ∑ i ∈ s, |a i*w i| ∧
    (∑ i ∈ s, |a i*w i|) ≤ 2^53-2^41 ∧ 2^53-2^41 < (2:ℤ)^53 := by
  refine ⟨abs_sum_le_sum_abs _ _, ?_, by norm_num⟩
  have term (i : I) (hi : i ∈ s) : |a i*w i| ≤ 2^31*4095 := by
    rw [abs_mul]
    exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by norm_num)
  refine (sum_le_sum term).trans ?_
  rw [sum_const, nsmul_eq_mul]
  omega

/--
id: F1573
from: [I0231, F1571]
keywords: [exact integer reconstruction, limb projection, field reduction]

Recombining the two integer projections gives the signed dot product
before applying reduction modulo the base-field prime.
-/
theorem merge (s : Finset I) (x a b w : I → ℤ)
    (decomp : ∀ i ∈ s, x i = a i + b i*2^32) :
    ∑ i ∈ s, x i*w i = (∑ i ∈ s, a i*w i) + (∑ i ∈ s, b i*w i)*2^32 := by
  rw [sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i hi => by rw [decomp i hi]; ring

/--
id: F1574
from: [I0231, F1568, E01939]
keywords: [response admission, asymmetric bound, radix eight, integer rejection]

A failed representability check for nine centered octal digits has
magnitude at least one more than the shorter positive endpoint.
-/
theorem rejected (z : ℤ) (bad : z < -76695844 ∨ 57521883 < z) :
    (57521884:ℝ) ≤ |(z:ℝ)| := by
  have h : (57521884:ℤ) ≤ |z| := by
    rcases bad with h | h
    · rw [abs_of_neg (by omega : z < 0)]
      omega
    · rw [abs_of_pos (by omega : z > 0)]
      omega
  exact_mod_cast h

/--
id: F1575
from: [I0231, F0047]
keywords: [Hoeffding bound, squared weights, conditional variance, sparse Fold]

Each output sees at most 370016 coefficients of magnitude at most 4095.
-/
theorem energy [Fintype I] (w : I → ℝ) (hc : Fintype.card I ≤ 373*32*31)
    (hw : ∀ i, |w i| ≤ 4095) : ∑ i, w i^2 ≤ 6204807554400 := by
  have h : (Fintype.card I : ℝ) ≤ 370016 := by exact_mod_cast hc
  have term (i : I) (_ : i ∈ (univ : Finset I)) : w i^2 ≤ (4095:ℝ)^2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (hw i) _
  refine (sum_le_sum term).trans ?_
  rw [sum_const, card_univ, nsmul_eq_mul]
  linarith

/--
id: F1576
from: [I0231, F0047, F1575]
keywords: [Akita Fold, uniform signs, joint shortness, subgaussian tail, Maverick]

Assume the signed weights are fixed before a uniform sign function.
Even sharing signs across every tested output, the mass of bad draws
is at most 2^(-358) of the sign cube. This is for one root only.
-/
theorem rescan [Fintype I] [DecidableEq I] [Fintype J] (w : J → I → ℝ)
    (terms : Fintype.card I ≤ 373*32*31) (count : Fintype.card J ≤ 2^25)
    (small : ∀ j i, |w j i| ≤ 4095) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ∃ j, 57521884 ≤ |Fold.signed (w j) s|) :
    (bad.card : ℝ) * 2^358 ≤ Fintype.card (I → Bool) := by
  have h := Fold.joint_tail w (by norm_num) (by norm_num)
    (fun j => energy (w j) terms (small j)) bad large
  have cap : (Fintype.card J : ℝ) ≤ 2^25 := by exact_mod_cast count
  have num : (2:ℝ)^384 ≤ exp (57521884^2 / (2 * 6204807554400)) := by
    calc
      _ ≤ (2.718:ℝ)^266 * (1 + 0.5) := by norm_num
      _ ≤ exp 1 ^ 266 * exp 0.5 := by
        have h1 : (2.718:ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
        have h2 : (1:ℝ) + 0.5 ≤ exp 0.5 := by linarith [add_one_le_exp (0.5:ℝ)]
        gcongr
      _ ≤ _ := by rw [← exp_nat_mul, ← exp_add, exp_le_exp]; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2^358)).trans ?_
  rw [neg_div, exp_neg]
  calc
    _ ≤ 2^25 * (2 * (Fintype.card (I → Bool) : ℝ) * ((2:ℝ)^384)⁻¹) * 2^358 := by gcongr
    _ = _ := by ring

end Akita.ModelResponse
