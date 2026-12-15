import Akita.ModelOpening

/-! I0265. Bound a whole convolution at once using the fixed public
matrix. A short input need not be statistically typical. -/
namespace Akita.LowBitOperators
open Finset Inner
variable {I : Type*}
set_option exponentiation.threshold 256

/--
id: F1732
from: [I0265]
keywords: [inner product, worst-case width, two-prime limit, 8192 positions]

The maximum product estimate exceeds the centered range. An L1
certificate of the proposed size leaves room even for the signed endpoint. -/
theorem margin :
    (8192:ℤ)*1024*32768*2^21 > 576394784491376640 ∧
    32768*(3:ℤ)*2^42 ≤ 576394784491376640 ∧
    (3:ℤ)*2^57*(1+2^22+2^43) < 2^127 := by decide

/--
id: F1733
from: [I0265]
keywords: [signed source, L1 bound, negacyclic inner commitment, short digit]

A single public mass estimate applies to every bounded source. -/
theorem mass (s : Finset I) (a x : I → ℤ) (m b : ℤ)
    (ha : (∑ i ∈ s, |a i|) ≤ m) (hb : 0 ≤ b) (hx : ∀ i ∈ s, |x i| ≤ b) :
    |dot s a x| ≤ m*b := by
  unfold dot
  calc
    _ ≤ ∑ i ∈ s, |a i*x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, |a i| * b := by
      apply sum_le_sum
      intro i hi
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hx i hi) (abs_nonneg _)
    _ ≤ _ := by rw [← sum_mul];exact mul_le_mul_of_nonneg_right ha hb

/--
id: F1734
from: [I0265]
keywords: [signed permutation, negacyclic rotation, subring shift, coefficient mass]

The same bound applies to all signed permutations, including the
negacyclic wrap signs. -/
theorem invariant [Fintype I] (e : Equiv.Perm I) (a r : I → ℤ)
    (hr : ∀ i, |r i| = 1) :
    (∑ i, |r i * a (e i)|) = ∑ i, |a i| := by
  simp_rw [abs_mul,hr,one_mul]
  exact Equiv.sum_comp e (fun i => |a i|)

/--
id: F1735
from: [I0265, F0576, F1733]
keywords: [CRT, signed digit, uniform certificate, two moduli]

Each public limb whose mass passes the check has a unique signed lift
for all allowed source coefficients at this position count. -/
theorem fixedMatrix (s : Finset I) (a x : I → ℤ)
    (ha : (∑ i ∈ s, |a i|) ≤ 3*2^42) (hx : ∀ i ∈ s, |x i| ≤ 32768)
    (u v : ℤ) (hu : dot s a x % p = u) (hv : dot s a x % q = v) :
    liftPair u v = dot s a x ∧ |dot s a x| ≤ 3*2^57 := by
  have h : |dot s a x| ≤ 3*2^57 := mass s a x _ 32768 ha (by decide) hx
  rw [← hu,← hv]
  exact ⟨liftExact _ (h.trans (by decide)), h⟩

/--
id: F1736
from: [I0265, F0576, F1733]
keywords: [sparse plane, short witness, reverse L1 test, signed product bound]

A bound on the source mass offers the dual condition for any public
limb with the original 21-bit magnitude. -/
theorem fixedSource (s : Finset I) (a x : I → ℤ)
    (hx : (∑ i ∈ s, |x i|) ≤ 3*2^36) (ha : ∀ i ∈ s, |a i| ≤ 2^21) :
    liftPair (dot s a x % p) (dot s a x % q) = dot s a x := by
  have h : |dot s x a| ≤ 3*2^57 := mass s x a _ (2^21) hx (by decide) ha
  have e : dot s a x = dot s x a := sum_congr rfl fun _ _ => mul_comm _ _
  rw [e]
  exact liftExact _ (h.trans (by decide))

end Akita.LowBitOperators
