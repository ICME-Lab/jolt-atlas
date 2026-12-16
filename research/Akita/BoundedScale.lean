import Akita.ReverseScale
import Akita.DiagonalPair

/-! I0513. Choose the numerator below the common range before rounding. -/
namespace Akita.BoundedScale
open Finset ReverseScale SmallNorm
noncomputable section

def below (d v : ℕ) := Nat.sqrt ((B*v)^2/d)

/--
id: F3454
from: [I0513, F3224, F3430, F3431, E03615]
keywords: [inverse square root, floor, common width, bounded scale]

The lower product is at most B, even if the numerator multiplier vanishes.
-/
theorem floorSpec (d v : ℕ) (t : ℝ) (hd : 0 < d) (hv : 0 < v) (ht : 0 < t)
    (eq : (d:ℝ) = (v:ℝ)^2*t^2) :
    (below d v:ℝ)*t ≤ B ∧ (B:ℝ) < ((below d v:ℝ)+1)*t := by
  let k := below d v
  have a : k^2*d ≤ (B*v)^2 := (Nat.le_div_iff_mul_le hd).mp (Nat.sqrt_le' _)
  have b : (B*v)^2 < (k+1)^2*d := (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_sqrt' _)
  have x : (k:ℝ)^2*d ≤ ((B:ℝ)*v)^2 := by exact_mod_cast a
  have y : ((B:ℝ)*v)^2 < ((k:ℝ)+1)^2*d := by exact_mod_cast b
  rw [eq] at x y
  have vp : 0 < (v:ℝ)^2 := by positivity
  have u : ((k:ℝ)*t)^2 ≤ (B:ℝ)^2 := by
    apply le_of_mul_le_mul_right _ vp
    convert x using 1 <;> ring
  have w : (B:ℝ)^2 < (((k:ℝ)+1)*t)^2 := by
    apply lt_of_mul_lt_mul_right _ vp.le
    convert y using 1 <;> ring
  exact ⟨(sq_le_sq₀ (by positivity) (by positivity)).mp u,
    lt_of_not_ge (fun h => w.not_ge (pow_le_pow_left₀ (by positivity) h 2))⟩

/--
id: F3455
from: [I0513, F3224, F3431, F3454, E03615]
keywords: [half width, floor multiplier, denominator, scale rounding]

Every positive lower candidate uses at least half the common width.
-/
theorem limited (a q : ℕ) (t : ℝ) (ha : 0 < a) (ht : 0 < t)
    (lo : (a:ℝ)*t ≤ 65536) (hi : 65536 < ((a:ℝ)+1)*t)
    (e : |(q:ℝ)-a*t| ≤ 1/2) : 32768 ≤ q ∧ q ≤ 65536 := by
  have h : (1:ℝ) ≤ a := by exact_mod_cast ha
  have s : 32768 < (a:ℝ)*t := by nlinarith [mul_le_mul_of_nonneg_right h ht.le]
  rw [abs_le] at e
  constructor
  · by_contra! bad
    have : (q:ℝ) ≤ 32767 := by exact_mod_cast (show q≤32767 by omega)
    linarith
  · by_contra! bad
    have : (65537:ℝ) ≤ q := by exact_mod_cast bad
    linarith

/--
id: F3456
from: [I0513, F3272, F3433, F3434, F3435, F3455, E03615]
keywords: [registered gain, causal bound, input radius, Euclidean budget, RMSNorm]

Test the actual gain envelope before requiring a larger numerator.
-/
theorem registered (x g : NormHistory.Vec) (q a t G u : ℝ)
    (ht : 0 < t) (hg : 0 ≤ G) (hu : 0 ≤ u)
    (round : |q-a*t| ≤ 1/2) (budget : u*G ≤ 96*q)
    (energy : ∑ i, x i^2 ≤ u^2*t^2) (gain : ∀ i, |g i| ≤ G) :
    ∑ i, (x i*a*g i-q*(x i/t*g i))^2 ≤ (48*q)^2 := by
  have main : (∑ i, (x i*a*g i-q*(x i/t*g i))^2)*t^2 ≤
      (∑ i, x i^2) * ((1/2:ℝ)*G)^2 := by
    rw [sum_mul,sum_mul]
    apply sum_le_sum
    intro i _
    rw [← mul_pow,show (x i*a*g i-q*(x i/t*g i))*t = x i*((a*t-q)*g i) by
      field_simp,mul_pow]
    apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
    rw [← sq_abs,abs_mul,abs_sub_comm]
    exact pow_le_pow_left₀ (by positivity)
      (mul_le_mul round (gain i) (abs_nonneg _) (by norm_num)) _
  apply le_of_mul_le_mul_right _ (by positivity : 0<t^2)
  calc
    _ ≤ _ := main
    _ ≤ u^2*t^2*((1/2:ℝ)*G)^2 := mul_le_mul_of_nonneg_right energy (sq_nonneg _)
    _ = (u*G/2)^2*t^2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right
      (pow_le_pow_left₀ (div_nonneg (mul_nonneg hu hg) (by norm_num : (0:ℝ) ≤ 2)) (by linarith only [budget] : u*G/2 ≤ 48*q) 2) (sq_nonneg _)

/--
id: F3457
from: [I0513, F1670, F3432, F3445, F3446, E03604, E03615]
keywords: [ordinary dictionary, complementary endpoints, variable divisor, displaced interval]

The recombined label and complement work at every width using a single dictionary.
-/
theorem label (q r : ℤ) (hq : 0 < q) :
    SharedDivisor.low q r ↔ ∃ j : ℤ, 0 ≤ j ∧ j ≤ (q-1)/65536 ∧
    let w := min 65536 q
    let y := r-min (65536*j) (q-w)
    SharedDivisor.low 65536 y ∧ SharedDivisor.low 65536 (w-1-y) := by
  by_cases h : q ≤ 65536
  · have t : (q-1)/65536=0 := by omega
    simp only [t,min_eq_right h,sub_self,SharedDivisor.low]
    constructor
    · intro hr
      exact ⟨0,le_rfl,le_rfl,by omega⟩
    rintro ⟨j,hj,up,ok⟩
    omega
  rw [ReverseScale.intervals 65536 q r (by decide) (by omega)]
  simp only [min_eq_left (le_of_not_ge h),SharedDivisor.low]
  constructor <;> rintro ⟨j,hj,up,ok⟩ <;> exact ⟨j,hj,up,by omega⟩

/--
id: F3458
from: [I0513, F2382, F3231, F3446, F3457, E03604, E03615]
keywords: [quadratic leaf, centered square, common terminal, parity]

Clear two factors of two instead of introducing any inverse in the source.
-/
theorem centered {F : Type*} [CommRing F] (p a t w : F) :
    4*((p+(a+t))*(p+(w-1-(a+t)))) =
      (2*p+w-1)^2-(2*a+(2*t-w+1))^2 := by ring

end
end Akita.BoundedScale
