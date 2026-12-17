import Akita.SplitOpening

/-! I0579. Narrow commitments for the same logical model. -/
namespace Akita.ShortSource
open Finset PackedResponse

/--
id: F3873
from: [I0578, I0579, E04068]
keywords: [signed byte, centered residue, point correction, exact weights]

On the subinterval of the ten-bit range a residual beyond the signed byte is exactly
one positive or negative unit of 256. A zero carry characterizes a fit.
-/
theorem low (x : ℤ) (small : -384 ≤ x ∧ x < 384) :
    let k := (x+128)/256
    let u := (x+128)%256-128
    (-128:ℤ) ≤ u ∧ u < 128 ∧ u+256*k = x ∧ |k| ≤ 1 ∧
      (k = 0 ↔ -128 ≤ x ∧ x < 128) := by
  simp only [abs_le]
  omega

/--
id: F3874
from: [I0576, I0579, E04068]
keywords: [point correction, sparse matrix, evaluation, multilinear projection]

A finite list of cell contributions can be removed after the application
has already used a rectangular table. The registration checks its contents.
-/
theorem cells {I J T A : Type*} [Fintype I] [Fintype J] [Fintype T]
    [DecidableEq I] [DecidableEq J] [CommRing A] (w : I → J → A)
    (r : T → I) (c : T → J) (v : T → A) (p : I → A) (q : J → A) :
    (∑ i, ∑ j, p i * q j * (w i j - ∑ e, if i = r e ∧ j = c e then v e else 0)) =
      (∑ i, ∑ j, p i * q j * w i j) - ∑ e, p (r e) * q (c e) * v e := by
  simp only [mul_sub, mul_sum, sum_sub_distrib]
  congr 1
  simp_rw [show ∀ i, (∑ j, ∑ e, p i * q j * (if i = r e ∧ j = c e then v e else 0)) =
    ∑ e, ∑ j, p i * q j * (if i = r e ∧ j = c e then v e else 0) from fun _ => sum_comm]
  rw [sum_comm]
  exact sum_congr rfl fun e _ => by simp [ite_and]

/--
id: F3875
from: [I0103, I0567, I0579, E04068]
keywords: [subring packing, retained axes, sparse correction, column split]

The extra high channel axes can join the nine row bits in the position
sum after correcting each retained half and before returning the native
partial. Hold the half and the tail fixed throughout.
-/
theorem retain {I H L A : Type*} [Fintype I] [Fintype H] [Fintype L] [CommRing A]
    (w v : I → H → L → A) (p : I → A) (h : H → A) (l : L → A) :
    (∑ i, ∑ a, (p i * h a) * ∑ k, l k * (w i a k - v i a k)) =
      ∑ a, ∑ k, (h a * l k) * ((∑ i, p i * w i a k) - ∑ i, p i * v i a k) := by
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun k _ => ?_
  rw [← sum_sub_distrib, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3876
from: [I0114, I0567, I0579, E04068]
keywords: [negacyclic rotation, signed displacement, 256 coefficients, sparse Fold]

Use a signed double window of 512 integers for all rotations in this ring.
-/
theorem rotation (i r : ℕ) (n : Bool) (w : ℕ → ℤ) (a : i < 256) (b : r < 256) :
    window 256 w (index 256 i r n) = shifted 256 w i r n := by
  have e : index 256 i r n % 256 = src 256 i r ∧
      (256 ≤ index 256 i r n ↔ (i < r ↔ n = false)) := by
    cases n <;> simp [index,src] <;> omega
  unfold window shifted
  rw [e.1,if_congr e.2 rfl rfl]
  cases n <;> by_cases h : i < r <;> simp [h]

/--
id: F3877
from: [I0579, F3827, E04068]
keywords: [single digit, sparse Fold, signed accumulation, prefix bound]

One signed lane suffices even for the ten-bit plane at the tested total mass.
Apply to every prefix of the expanded rotations.
-/
theorem lane {I : Type} (s : Finset I) (c x : I → ℤ)
    (h : ∑ i ∈ s, |c i| ≤ 298 * 53) (b : ∀ i ∈ s, |x i| ≤ 512) :
    |∑ i ∈ s, c i*x i| ≤ 8086528 ∧ 8086528 < (2:ℤ)^23 := by
  exact ⟨SplitOpening.mass s c x (298*53) 512 b h (by decide), by decide⟩

end Akita.ShortSource
