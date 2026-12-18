import Akita.SignedRoot

/-! Lossless signed-byte products on the registered trace and its corrections. -/
namespace Akita.ByteGemm
open Finset Inner
variable {I : Type*}

def lo (w : ℤ) := w % 256 - 128
def hi (w : ℤ) := w / 256

/--
id: F5531
from: [I0739, F5518]
keywords: [signed byte, signed root, exact integer arithmetic, centering]

All signed 16-bit words use the same bias. Both endpoint digits fit.
-/
theorem bytes (w : ℤ) (h : -32768 ≤ w ∧ w < 32768) :
    w = lo w + 256 * hi w + 128 ∧
    -128 ≤ lo w ∧ lo w < 128 ∧ -128 ≤ hi w ∧ hi w < 128 := by
  unfold lo hi
  omega

/--
id: F5532
from: [I0739, F5514]
keywords: [integer GEMM, signed byte, partial sum, tensor core]

The bound applies to every subset in a byte plane. No signed int32
accumulator over these inner dimensions can overflow from exact products.
-/
theorem partialBound (s : Finset I) (n : s.card ≤ 9728) (a b : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 128) (hb : ∀ i ∈ s, |b i| ≤ 128) :
    |dot s a b| < 2^31 :=
  lt_of_le_of_lt (SignedRoot.bound s _ n a b _ _ ha hb (by decide) (by decide))
    (by norm_num)

/--
id: F5533
from: [I0739, F5531]
keywords: [integer GEMM, bias correction, four products, signed word]

A rectangle of four products and the two row sums suffice for the
unmodified signed-word result.
-/
theorem combine (s : Finset I) (a b : I → ℤ)
    (ha : ∀ i ∈ s, -32768 ≤ a i ∧ a i < 32768)
    (hb : ∀ i ∈ s, -32768 ≤ b i ∧ b i < 32768) :
    dot s (lo ∘ a) (lo ∘ b) +
      256 * (dot s (lo ∘ a) (hi ∘ b) + dot s (hi ∘ a) (lo ∘ b)) +
      65536 * dot s (hi ∘ a) (hi ∘ b) +
      128 * ((∑ i ∈ s, a i) + (∑ i ∈ s, b i) - 128 * s.card) = dot s a b := by
  have c : 128 * (s.card : ℤ) = ∑ _i ∈ s, (128:ℤ) := by
    rw [sum_const, nsmul_eq_mul, mul_comm]
  rw [c]
  simp only [dot, mul_sum, ← sum_add_distrib, ← sum_sub_distrib, Function.comp_apply]
  refine sum_congr rfl fun i h => ?_
  have wa := (bytes _ (ha i h)).1
  have wb := (bytes _ (hb i h)).1
  linear_combination (128 - b i) * wa + (-lo (a i) - 256 * hi (a i)) * wb

/--
id: F5534
from: [I0739, F5533]
keywords: [sparse correction, overlap, registered weights, direction, cross term]

The first correction uses the stored left word and the second uses the
full right value. Intersecting supports contribute exactly once.
-/
theorem edits (s : Finset I) (a b u v : I → ℤ) :
    dot s a b + dot s a v + dot s u (fun i => b i + v i) =
    dot s (fun i => a i + u i) (fun i => b i + v i) := by
  simp only [dot, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

end Akita.ByteGemm
