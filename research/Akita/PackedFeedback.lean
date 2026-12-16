import Akita.PairClock
import Akita.IntervalStride

/-! I0514. One nonlinear return in an otherwise rectangular representation. -/
namespace Akita.PackedFeedback
open SharedDivisor Finset
noncomputable section

/--
id: F3459
from: [I0514, F1737, F1749, F3449, E03618, E03619]
keywords: [packed digit, simultaneous quotient, independent rounding, shared alphabet]

The low part of y selects the second high digit even when either
family of intervals overlaps. The high part selects the first.
-/
theorem rectangle (B a b C H r s : ℤ) (ha : 0 < a) (hb : 0 < b)
    (hc : 0 < C ∧ C ≤ B) (hh : 0 < H ∧ H ≤ B) :
    (∃ y, low (b*a) y ∧ low B (r-C*(y/b)) ∧ low B (s-H*(y%b))) ↔
    low (B+C*(a-1)) r ∧ low (B+H*(b-1)) s := by
  rw [← IntervalStride.image B (a-1) C r (by omega) hc,
    ← IntervalStride.image B (b-1) H s (by omega) hh]
  constructor
  · rintro ⟨y,⟨h1,h2⟩,hx,hz⟩
    have l := (Int.le_ediv_iff_mul_le hb (a:=0) (b:=y)).mpr (by simpa)
    have t : y/b < a := (Int.ediv_lt_iff_lt_mul hb).mpr (by rwa [mul_comm])
    exact ⟨⟨y/b,l,by omega,hx⟩,⟨y%b,Int.emod_nonneg y hb.ne',
      by have := Int.emod_lt_of_pos y hb; omega,hz⟩⟩
  · rintro ⟨⟨j,hj,hj',hx⟩,⟨t,ht,ht',hz⟩⟩
    have ht2 : t < b := by omega
    have hq : (t+b*j)/b = j := by rw [Int.add_mul_ediv_left _ _ hb.ne',
      Int.ediv_eq_zero_of_lt ht ht2,zero_add]
    have hr : (t+b*j)%b = t := by simp [Int.emod_eq_of_lt ht ht2]
    refine ⟨t+b*j,⟨by positivity,?_⟩,by simpa only [hq],by simpa only [hr]⟩
    have := mul_le_mul_of_nonneg_left (show j+1 ≤ a by omega) hb.le
    rw [mul_add,mul_one] at this
    omega

/--
id: F3460
from: [I0514, F2901, F3016, F3459, E03618, E03619]
keywords: [packed quotient, weighted lookup, endpoint, middle word, triangular feedback]

The two lows require just one weighted nonlinear value at each site.
-/
theorem project {F : Type*} [CommRing F] (b j t y p q r s C H : F)
    (ep : y=b*j+t) :
    b*(p*(r-C*j)+q*(s-H*t)) =
      b*(p*r+q*s)-p*C*y+(p*C-b*q*H)*t := by
  rw [ep]
  ring

/--
id: F3461
from: [I0514, F1749, F3459, E03613, E03618, E03619]
keywords: [query sublattice, scalar rounding, structured query, short digit]

When the second residual has a certified b factor the high digit
of the first residual suffices without any nonlinear return.
-/
theorem lattice (B a b C r z : ℤ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < C ∧ C ≤ B) :
    (∃ j, low a j ∧ low B (r-C*j) ∧ low B z) ↔
      low (B+C*(a-1)) r ∧ low (b*B) (b*z) := by
  rw [← IntervalStride.image B (a-1) C r (by omega) hc]
  have h : low (b*B) (b*z) ↔ low B z := by
    unfold low
    rw [mul_lt_mul_iff_right₀ hb,show 0 ≤ b*z ↔ 0 ≤ z by
      simpa using (mul_le_mul_iff_right₀ hb (b:=0) (c:=z))]
  rw [h]
  constructor
  · rintro ⟨j,⟨h1,h2⟩,x,w⟩
    exact ⟨⟨j,h1,by omega,x⟩,w⟩
  · rintro ⟨⟨j,h1,h2,x⟩,w⟩
    exact ⟨j,⟨h1,by omega⟩,x,w⟩

/--
id: F3462
from: [I0514, F1749, F3459, E03619]
keywords: [feedback gate, common stride, ceiling, varying width]

Align the 25-bit numerator divisor to the entire 512 by 128 alphabet.
-/
theorem stride (k : ℤ) (h : 2 ≤ k ∧ k ≤ 512) :
    let C := (65536*(k-1)+510)/511
    let D := 65536+C*511
    0 < C ∧ C ≤ 65536 ∧ 65536*k ≤ D ∧ D ≤ 65536*k+510 ∧ D ≤ 33554432 := by
  dsimp
  omega

/--
id: F3463
from: [I0514, F1749, F2859, F3459, E03620]
keywords: [range span, affine decoding, box, saturation, shared digit]

For a full cube with valid image and both extrema attained, an
integer affine map has diameter divisible by the one-digit span.
-/
theorem span {I : Type*} [Fintype I] (B c M : ℤ) (hb : 1 < B) (w : I → ℤ)
    (safe : ∀ x : I → ℤ, (∀ i, low B (x i)) → low M (c+∑ i, w i*x i))
    (lo : ∃ x : I → ℤ, (∀ i, low B (x i)) ∧ c+∑ i, w i*x i=0)
    (hi : ∃ x : I → ℤ, (∀ i, low B (x i)) ∧ c+∑ i, w i*x i=M-1) :
    B-1 ∣ M-1 := by
  let a (i : I) := if w i < 0 then B-1 else 0
  let b (i : I) := if w i < 0 then 0 else B-1
  obtain ⟨x,hx,ex⟩ := lo
  obtain ⟨y,hy,ey⟩ := hi
  have ea := safe a (by intro i; unfold a low; split <;> omega)
  have eb := safe b (by intro i; unfold b low; split <;> omega)
  have ha : ∑ i, w i*a i ≤ ∑ i, w i*x i := sum_le_sum fun i _ => by
    obtain ⟨h,g⟩ := hx i
    unfold a
    split
    · exact mul_le_mul_of_nonpos_left (by omega) (by omega)
    · exact mul_le_mul_of_nonneg_left h (by omega)
  have hbb : ∑ i, w i*y i ≤ ∑ i, w i*b i := sum_le_sum fun i _ => by
    obtain ⟨h,g⟩ := hy i
    unfold b
    split
    · exact mul_le_mul_of_nonpos_left h (by omega)
    · exact mul_le_mul_of_nonneg_left (by omega) (by omega)
  have eq : M-1=(∑ i, w i*b i)-(∑ i, w i*a i) := by unfold low at ea eb; omega
  rw [eq,← sum_sub_distrib]
  apply dvd_sum
  intro i _
  unfold a b
  split <;> simp

/--
id: F3464
from: [I0514, F2859, F3463, E03620]
keywords: [saturated pair, diameter, affine read, quotient lower bound]

A nontrivial inner radix cannot satisfy the span condition.
-/
theorem obstruction (B k : ℤ) (hk : 1 < k ∧ k < B) : ¬ B-1 ∣ B*k-1 := by
  intro d
  have h : B-1 ∣ k-1 := by
    convert dvd_sub d (dvd_mul_right (B-1) k) using 1
    ring
  have := Int.le_of_dvd (show 0 < k-1 by omega) h
  omega

end
end Akita.PackedFeedback
