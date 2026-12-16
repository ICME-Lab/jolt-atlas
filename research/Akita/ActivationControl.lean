import Akita.VirtualSwiGLU

/-! I0444. Completeness at the full output envelope, diagonal scaling
and the compact activation-only control of I0443. -/
namespace Akita.ActivationControl
open Finset

/--
id: F3026
from: [I0444, F0058, F2965, F2968, F3021, E03135]
keywords: [integer lift, signed rescale, exact quotient, saturation, Akita fp64]

At the full numerator bound the rounded value can need thirty magnitude
bits. Even the largest allowed reconstructed word lifts uniquely. -/
theorem lift (x y a b : ℤ) (hx : |x| ≤ 2^62) (hy : |y| ≤ 2^30)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (e : (x : ZMod RoundTie.P) = ((2^32*y+a+65536*b-2^31 : ℤ) : ZMod RoundTie.P)) :
    y=(x+2^31)/2^32 ∧ a+65536*b=(x+2^31)%2^32 := by
  have := Parity.no_wrap (M:=2^62+2^31) (hx.trans (by decide))
    (by rw [abs_le] at hy ⊢; omega) (by decide) e
  omega

/--
id: F3027
from: [I0444, F3026, E03135, E03136]
keywords: [rounding completeness, extreme row, bit bound]

Every true quotient of a numerator in this envelope is admitted by
the proposed signed boundary. Both signs can reach its endpoints. -/
theorem complete (x : ℤ) (hx : |x| ≤ 2^62) :
    |(x+2^31)/2^32| ≤ 2^30 ∧ ((2:ℤ)^62+2^31)/2^32=2^30 ∧
      (-(2:ℤ)^62+2^31)/2^32 = -(2^30) := by
  rw [abs_le] at hx ⊢
  omega

/--
id: F3028
from: [I0444, F3018, F3019, F3020, E03124]
keywords: [diagonal scaling, integer energy, floor bound, per-channel scale]

The verifier can clear the common diagonal denominator C in the energy
check while retaining a floor square-root bound on the unscaled dot. -/
theorem cleared {I : Type*} [Fintype I] (h w c r : I → ℤ) (M C L : ℤ)
    (hc : 0 < C) (hm : 0 ≤ M) (den : ∀ i, r i*c i=C)
    (row : ∑ i, (h i*r i)^2 ≤ (C*L)^2)
    (cert : L^2*(∑ i, (w i*c i)^2) < (M+1)^2) :
    |∑ i, h i*w i| ≤ M := by
  have scaled : (∑ i, (h i*r i)*(w i*c i)) = C*(∑ i, h i*w i) := by
    rw [mul_sum]
    apply sum_congr rfl
    intro i _
    rw [← den i]
    ring
  have x := (sum_mul_sq_le_sq_mul_sq univ (fun i => h i*r i) (fun i => w i*c i)).trans
    (mul_le_mul_of_nonneg_right row (sum_nonneg fun _ _ => sq_nonneg _))
  rw [scaled, mul_pow, mul_pow, mul_assoc] at x
  have a := (le_of_mul_le_mul_left x (by positivity : 0 < C^2)).trans_lt cert
  by_contra! h0
  have b := pow_le_pow_left₀ (by omega : 0 ≤ M+1)
    (show M+1 ≤ |∑ i, h i*w i| by omega) 2
  rw [sq_abs] at b
  exact a.not_ge b

/--
id: F3029
from: [I0444, I0443, F3025, E03128]
keywords: [activation key, single collision, compression, lookup]

A fixed wrong address and activation pair can coincide with a fixed
table pair at most once. This covers even an invalid activation at
the correct raw address. -/
theorem collision {F : Type*} [Field F] (x y u v a b : F)
    (ne : (x,u) ≠ (y,v)) (p : x+a*u = y+a*v) (q : x+b*u = y+b*v) : a=b := by
  by_cases h : x=y
  · subst y
    have z : u ≠ v := by intro t; exact ne (by rw [t])
    apply mul_right_cancel₀ (sub_ne_zero.mpr z)
    linear_combination p - q
  exact VirtualSwiGLU.uniqueMask x y u v a b h p q

/--
id: F3030
from: [I0444, F3022, F3023, E03128, E03130]
keywords: [activation control, signed shift, merged opening, terminal claim]

A common signed bias on an activation witness affects both the projected
Down claim and the independently mixed compressed-key terminal. -/
theorem centered {I : Type*} [Fintype I] {F : Type*} [CommRing F]
    (a w p : I → F) (r m : F) :
    (∑ i, w i*a i) - (∑ i, w i) +
      m*((∑ i, p i*(r*a i))-r*(∑ i, p i)) =
    ∑ i, (w i+m*r*p i)*(a i-1) := by
  simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3031
from: [I0444, F3022, E03132]
keywords: [exact GEMM, signed split, partial sum, virtual Up]

Splitting at 23 bits suffices for both absolute product-sum envelopes
of a Down row, including mixed signs at the input boundary. -/
theorem splitBound {I : Type*} [Fintype I] (v w : I → ℤ)
    (n : Fintype.card I ≤ 3072) (hv : ∀ i, |v i| ≤ 2^47)
    (hw : ∀ i, |w i| ≤ 2^15) :
    (∑ i, |(v i / 2^23) * w i|) < 2^53 ∧
    (∑ i, |(v i % 2^23) * w i|) < 2^53 := by
  have budget (u : I → ℤ) (h : ∀ i, |u i| ≤ 2^24) :
      (∑ i, |u i*w i|) < 2^53 := by
    have a (i : I) : |u i*w i| ≤ (2:ℤ)^24*2^15 := by
      rw [abs_mul]
      exact mul_le_mul (h i) (hw i) (abs_nonneg _) (by norm_num)
    apply lt_of_le_of_lt (sum_le_sum (s:=univ) (fun i _ => a i))
    rw [sum_const,card_univ,nsmul_eq_mul]
    omega
  constructor
  · apply budget (fun i => v i / 2^23)
    intro i
    have := hv i
    rw [abs_le] at this ⊢
    omega
  · apply budget (fun i => v i % 2^23)
    intro i
    rw [abs_le]
    omega

end Akita.ActivationControl
