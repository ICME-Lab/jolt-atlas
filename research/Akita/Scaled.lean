import Akita.BitCount
import Akita.Extraction

/-! The signed source S has the same Boolean meaning as Y = (1+S)/2.
Only the Fold response, after the group target has been bound, is halved.
The coordinate-wise integer shift is independent of the branches. -/

namespace Akita.Scaled
open Fold Finset

/--
id: F0152
from: [I0075, F0140, F0145]
keywords: [scaled response, Boolean Fold, biased accumulator]

The biased byte accumulator has exactly the right center for the odd
source. It suffices to subtract half the number of contributions once.
-/
theorem center {I : Type*} (s : Finset I) (neg b : I → Bool) :
    (∑ i ∈ s, BitFold.side (neg i) (2*BitFold.bit (b i)-1)) =
      2 * (BitFold.response s neg b + BitFold.negs s neg) - s.card := by
  unfold BitFold.response BitFold.negs
  rw [← sum_add_distrib, mul_sum]
  have e : (s.card:ℤ) = ∑ _ ∈ s, (1:ℤ) := by simp
  rw [e, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  cases neg i <;> cases b i <;> norm_num [BitFold.side,BitFold.bit]

/--
id: F0153
from: [I0075, F0080, F0148]
keywords: [scaled response, Boolean Fold, three-digit alphabet]

The three short digits and a public constant represent exactly the
desired range of the half response.
-/
theorem alphabet (z : ℤ) : (-256 ≤ z ∧ z ≤ 255) ↔
    ∃ a b c : ℤ, (-4 ≤ a ∧ a ≤ 3) ∧ (-4 ≤ b ∧ b ≤ 3) ∧ (-4 ≤ c ∧ c ≤ 3) ∧
      z = 36 + a + 8*b + 64*c := by
  constructor
  · intro h
    obtain ⟨a,b,c,ha,hb,hc,eq⟩ := (Selector.octal (z-36)).mp (by omega)
    exact ⟨a,b,c,ha,hb,hc,by omega⟩
  · rintro ⟨a,b,c,ha,hb,hc,eq⟩
    omega

/--
id: F0154
from: [I0073, I0075, F0133]
keywords: [scaled response, Boolean Fold, Booleanity]

Converting the signed opening back to bits preserves the quadratic
Boolean check and keeps the numeric and address claims unchanged.
-/
theorem bit_iff {F : Type*} [Field F] (two : (2:F) ≠ 0) (s y : F) (code : s = 2*y-1) :
    (s^2 = 1 ↔ y*(y-1) = 0) ∧ (s+1)/2 = y := by
  have h : s^2-1 = 2*(2*(y*(y-1))) := by rw [code]; ring
  constructor
  · rw [← sub_eq_zero, h, mul_eq_zero, mul_eq_zero]
    simp [two]
  · rw [code, sub_add_cancel, mul_div_cancel_left₀ _ two]

variable {R X Y I : Type*} [CommRing R] [Fintype I]
  [AddCommGroup X] [Module R X] [AddCommGroup Y] [Module R Y]

/--
id: F0155
from: [I0076, F0005, F0070, F0145]
keywords: [scaled response, Boolean Fold, rescaled check]

An exact response check at the original scale is equivalent to a
check with the original challenges and halved targets. The linear map
may contain both the inner commitment and the opening projection.
-/
theorem test (H : X →ₗ[R] Y) (a : I → R) (e : I → Y) (w : X) {r : R}
    (half : 2*r = 1) :
    H ((2:R) • w) = response a e ↔ H w = response a (fun i => r • e i) := by
  have shift : ∀ b : R, response a (fun i => b • e i) = b • response a e := by
    intro b
    unfold response
    rw [smul_sum]
    exact sum_congr rfl fun i _ => smul_comm _ _ _
  rw [shift, map_smul]
  constructor
  · intro h
    rw [← h, smul_smul, mul_comm r, half, one_smul]
  · intro h
    rw [h, smul_smul, half, one_smul]

/--
id: F0156
from: [I0076, F0008, F0036, F0155]
keywords: [scaled response, Boolean Fold, fork extraction]

A fork gives the original image after doubling the extracted value.
The small object is still the difference of the digit reconstructions.
The common offset cancels even if the responses are malicious.
-/
theorem recover (H : X →ₗ[R] Y) {a b : I → R} {i : I}
    (same : ∀ j, j ≠ i → a j = b j) (unit : IsUnit (a i - b i))
    (e : I → Y) (offset z z' : X) {r : R} (half : 2*r = 1)
    (ha : H ((2:R) • (offset + z)) = response a e)
    (hb : H ((2:R) • (offset + z')) = response b e) :
    ∃ x, H ((2:R) • x) = e i ∧ (a i-b i) • x = z-z' := by
  let d := a i - b i
  let x := (↑unit.unit⁻¹ : R) • (z-z')
  have hx : d • x = z-z' := by
    unfold d x
    rw [smul_smul, unit.mul_val_inv, one_smul]
  have link : (offset+z)-(offset+z') = (a i-b i) • x := by
    rw [add_sub_add_left_eq_sub]
    exact hx.symm
  have check := fork_relation H same unit link ((test _ _ _ _ half).mp ha)
    ((test _ _ _ _ half).mp hb)
  exact ⟨x, by rw [map_smul, check, smul_smul, half, one_smul], hx⟩

omit [Fintype I] in
/--
id: F0157
from: [I0076, F0038, F0153, F0156]
keywords: [scaled response, Boolean Fold, kernel collision]

A collision at the original scale gives a kernel vector at the
shorter scale. For 31 taps, the denominator difference has operator
bound 62. The interval diameter 511 applies after canceling the offset.
-/
theorem collision (H : X →ₗ[R] Y) (x y : X) {r : R} (half : 2*r = 1)
    (ne : (2:R) • x ≠ (2:R) • y) (he : H ((2:R) • x) = H ((2:R) • y))
    {d e : R} (hd : IsUnit d) (he' : IsUnit e)
    (size : X → ℕ) (sub : ∀ u v, size (u - v) ≤ size u + size v)
    (sd : ∀ u, size (d • u) ≤ 62 * size u)
    (se : ∀ u, size (e • u) ≤ 62 * size u)
    (bx : size (d • x) ≤ 511) (by' : size (e • y) ≤ 511) :
    ∃ v : X, H v = 0 ∧ v ≠ 0 ∧ size v ≤ 63364 := by
  have eq : H x = H y := by
    rw [map_smul, map_smul] at he
    have h := congrArg (fun z => r • z) he
    simpa only [smul_smul, mul_comm r, half, one_smul] using h
  have diff : x ≠ y := fun h => ne (by rw [h])
  exact weak_collision H diff eq hd he' size sub sd se bx by'

end Akita.Scaled
