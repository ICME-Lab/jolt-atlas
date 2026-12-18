import Akita.Inner

/-! Integer interfaces for the three signed root kernels. -/
namespace Akita.SignedRoot
open Finset Inner
variable {I : Type*}

/--
id: F5514
from: [I0735, F1578]
keywords: [signed convolution, dot product, accumulator, absolute bound]

A cardinality bound applies to any intermediate subset, independently of the
order of reduction and signs of the products.
-/
theorem bound (s : Finset I) (n : ℕ) (hn : s.card ≤ n) (a w : I → ℤ)
    (A B : ℤ) (ha : ∀ i ∈ s, |a i| ≤ A) (hw : ∀ i ∈ s, |w i| ≤ B)
    (hA : 0 ≤ A) (hB : 0 ≤ B) : |dot s a w| ≤ n * (A * B) := by
  unfold dot
  calc
    _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, A * B := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) hA
    _ ≤ _ := by
      rw [sum_const, nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hn) (mul_nonneg hA hB)

/--
id: F5515
from: [I0735, F5514, F0576]
keywords: [signed root, CRT, negacyclic convolution, split matrix, int16]

Two exact residues suffice for one balanced 22-bit matrix digit against
an arbitrary signed 16-bit trace. The signs can include the wrap signs.
-/
theorem traceLift (s : Finset I) (hn : s.card ≤ 2048 * 1024) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 2^21) (hw : ∀ i ∈ s, |w i| ≤ 32768) :
    liftPair (dot s a w % p) (dot s a w % q) = dot s a w ∧ |dot s a w| ≤ 2^57 := by
  have h := bound s _ hn a w _ _ ha hw (by norm_num) (by norm_num)
  exact ⟨liftExact _ (h.trans (by norm_num)), h.trans (by norm_num)⟩

/--
id: F5516
from: [I0735, F5514, F0382]
keywords: [signed response, int32, accumulator, challenge weight, partial sum]

Every partial sum fits in a signed 32-bit word, including all equal signs,
zeros in the physical suffix and the negative endpoint of int16.
-/
theorem response (s : Finset I) (hn : s.card ≤ 512 * 41) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 2) (hw : ∀ i ∈ s, |w i| ≤ 32768) :
    |dot s a w| ≤ 1375731712 ∧ |dot s a w| < 2^31 := by
  have h := bound s _ hn a w _ _ ha hw (by norm_num) (by norm_num)
  exact ⟨h.trans (by norm_num), lt_of_le_of_lt h (by norm_num)⟩

/--
id: F5517
from: [I0735, F0382]
keywords: [double buffer, signed response, negacyclic convolution, address]

An unwrapped read of a negative copy followed by a positive copy
accounts for the sign and never reads outside either copy.
-/
theorem doubled (d i t : ℕ) (hi : i < d) (ht : t < d) (w : ℕ → ℤ) :
    i + d - t < 2*d ∧
    (if i + d - t < d then -w (i + d - t) else w (i + d - t - d)) =
      if i < t then -w (d - t + i) else w (i - t) := by
  refine ⟨by omega, ?_⟩
  by_cases h : i < t
  · rw [if_pos (by omega : i + d - t < d), if_pos h,
        show i + d - t = d - t + i by omega]
  · rw [if_neg (by omega : ¬i + d - t < d), if_neg h,
        show i + d - t - d = i - t by omega]

/--
id: F5518
from: [I0735, F5514]
keywords: [packing, signed product, bias, integer dot product, coefficient]

Centering one unsigned half-word lets a signed multiply-add accumulate
the dot product. Its correction uses only the common sum of inputs.
All three intermediates have a signed 64-bit representation.
-/
theorem biased (s : Finset I) (hn : s.card ≤ 4096) (u w : I → ℤ)
    (hu : ∀ i ∈ s, 0 ≤ u i ∧ u i < 2^32) (hw : ∀ i ∈ s, |w i| ≤ 32768) :
    let z := dot s (fun i => u i - 2^31) w
    let b := 2^31 * ∑ i ∈ s, w i
    z + b = dot s u w ∧ |z| ≤ 2^58 ∧ |b| ≤ 2^58 ∧ |z + b| ≤ 2^59 := by
  have hz := bound s _ hn (fun i => u i - 2^31) w (2^31) _ (by
    intro i hi
    change |u i - 2^31| ≤ 2^31
    have := hu i hi
    rw [abs_le]
    omega) hw (by norm_num) (by norm_num)
  have hb := bound s _ hn (fun _ => (2:ℤ)^31) w (2^31) _ (by
    intros
    norm_num) hw (by norm_num) (by norm_num)
  rw [dot, ← mul_sum] at hb
  refine ⟨?_, hz.trans (by norm_num), hb.trans (by norm_num), ?_⟩
  · simp only [dot, sub_mul, sum_sub_distrib, mul_sum, sub_add_cancel]
  · exact (abs_add_le _ _).trans ((add_le_add hz hb).trans (by norm_num))

/--
id: F5519
from: [I0735, F5518]
keywords: [packing, signed root, field weight, radix decomposition]

Recombine the two corrected dot products once per lane. The equation
holds over the integers before reduction modulo the base field.
-/
theorem recombine (s : Finset I) (a w : I → ℤ) :
    dot s (fun i => a i % 2^32) w +
      2^32 * dot s (fun i => a i / 2^32) w = dot s a w := by
  simp only [dot, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, ← add_mul, Int.emod_add_mul_ediv]

end Akita.SignedRoot
