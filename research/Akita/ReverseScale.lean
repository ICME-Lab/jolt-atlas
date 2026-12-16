import Akita.NormHistory
import Akita.GuardedUpdate
import Akita.IntervalStride

/-! I0509. Round a denominator to preserve one separable scaling. -/
namespace Akita.ReverseScale
open Finset SmallNorm SharedDivisor
noncomputable section
abbrev B : ℕ := 65536
def slope (d v : ℕ) := Nat.sqrt (((B*v)^2-1)/d)+1
def den (d v : ℕ) := nearest (slope d v*d) (v^2*d)

/--
id: F3430
from: [I0509, F3224, E03588]
keywords: [RMSNorm, integer ceiling, inverse scale, square root]

At inverse scale t the integer numerator multiplier is the first one
whose product with t reaches the common table size.
-/
theorem ceiling (d v : ℕ) (t : ℝ) (hd : 0 < d) (hv : 0 < v) (ht : 0 < t)
    (eq : (d:ℝ) = (v:ℝ)^2*t^2) :
    ((slope d v:ℝ)-1)*t < B ∧ (B:ℝ) ≤ (slope d v:ℝ)*t := by
  let k := Nat.sqrt (((B*v)^2-1)/d)
  have pos : 0 < (B*v)^2 := by unfold B; positivity
  have a : k^2*d ≤ (B*v)^2-1 := (Nat.le_div_iff_mul_le hd).mp (Nat.sqrt_le' _)
  have b : (B*v)^2-1 < (k+1)^2*d := (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_sqrt' _)
  have x : (k:ℝ)^2*d < ((B:ℝ)*v)^2 := by
    exact_mod_cast (show k^2*d < (B*v)^2 by omega)
  have y : ((B:ℝ)*v)^2 ≤ ((k:ℝ)+1)^2*d := by
    exact_mod_cast (show (B*v)^2 ≤ (k+1)^2*d by omega)
  rw [eq] at x y
  have vp : 0 < (v:ℝ)^2 := by positivity
  have u : ((k:ℝ)*t)^2 < (B:ℝ)^2 := by
    apply lt_of_mul_lt_mul_right _ vp.le
    convert x using 1 <;> ring
  have w : (B:ℝ)^2 ≤ (((k:ℝ)+1)*t)^2 := by
    apply le_of_mul_le_mul_right _ vp
    convert y using 1 <;> ring
  change (((k+1:ℕ):ℝ)-1)*t < B ∧ (B:ℝ) ≤ ((k+1:ℕ):ℝ)*t
  push_cast
  rw [add_sub_cancel_right]
  exact ⟨lt_of_not_ge (fun h => u.not_ge (pow_le_pow_left₀ (by positivity) h 2)),
    (sq_le_sq₀ (by positivity) (by positivity)).mp w⟩

/--
id: F3431
from: [I0509, F3224, F3429, F3430, E03588]
keywords: [adaptive divisor, integer root, dyadic alphabet, denominator cap]

All denominators for 16 ≤ u ≤ 32 and S ≤ 2^56 fit the loose lift.
-/
theorem schedule (d v : ℕ) (t : ℝ) (hd : 0 < d) (hv : 32 ≤ v)
    (small : d ≤ 2^58+4295) (ht : 0 < t) (eq : (d:ℝ) = (v:ℝ)^2*t^2) :
    B ≤ den d v ∧ den d v ≤ 2^24 ∧ |(den d v:ℝ)-slope d v*t| ≤ 1/2 := by
  have h := ceiling d v t hd (by omega) ht eq
  have a := roundScale (slope d v*d) (v^2*d) (by
    have vp : 0<v := by omega
    positivity)
    ((slope d v:ℝ)*t) (by positivity) (by push_cast; rw [eq]; ring)
  change |(den d v:ℝ)-slope d v*t| ≤ 1/2 at a
  refine ⟨?_,?_,a⟩
  · by_contra! bad
    have hi : (den d v:ℝ)+1 ≤ B := by exact_mod_cast bad
    linarith [(abs_le.mp a).1,h.2]
  have cap : (slope d v:ℝ)*t < (2:ℝ)^24+1/2 := by
    by_cases one : slope d v = 1
    · have sd : (d:ℝ) ≤ 2^58+4295 := by exact_mod_cast small
      have vl : (32:ℝ) ≤ v := by exact_mod_cast hv
      have tl := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by norm_num) vl 2) (sq_nonneg t)
      rw [one,Nat.cast_one,one_mul]
      nlinarith
    have al : (2:ℝ) ≤ slope d v := by
      exact_mod_cast (show 2 ≤ slope d v by unfold slope at *; omega)
    have less := h.1
    unfold B at less
    push_cast at less
    nlinarith [mul_le_mul_of_nonneg_right al ht.le]
  by_contra! bad
  have hi : (2:ℝ)^24+1 ≤ den d v := by exact_mod_cast bad
  linarith [(abs_le.mp a).2]

/--
id: F3432
from: [I0509, F1749, F1750, F3376, F3431, E03587]
keywords: [shifted interval, public spill, histogram, arbitrary denominator]

A clipped final interval gives exact coverage with ceil(q/b) choices.
-/
theorem intervals (b q r : ℤ) (hb : 0 < b) (hq : b ≤ q) :
    low q r ↔ ∃ j : ℤ, 0 ≤ j ∧ j ≤ (q-1)/b ∧ low b (r-min (b*j) (q-b)) := by
  constructor
  · rintro ⟨hr,top⟩
    refine ⟨r/b,Int.ediv_nonneg hr hb.le,
      Int.ediv_le_ediv hb (by omega),?_⟩
    have m := Int.emod_nonneg r hb.ne'
    have u := Int.emod_lt_of_pos r hb
    have w := Int.emod_add_mul_ediv r b
    unfold low
    omega
  rintro ⟨j,hj,_,a,z⟩
  have h := mul_nonneg hb.le hj
  unfold low
  omega

/--
id: F3433
from: [I0509, F3224, F3232, F3390, F3431, E03588]
keywords: [rank one, inverse scale, gain, norm budget, adaptive divisor]

Error is independent of the number of distinct gain coefficients.
-/
theorem error (x g : NormHistory.Vec) (q a t : ℝ)
    (hq : 65536 ≤ q) (ht : 0 < t) (round : |q-a*t| ≤ 1/2)
    (energy : ∑ i, x i^2 ≤ 32^2*t^2) (hg : ∀ i, |g i| ≤ 196608) :
    ∑ i, (x i*a*g i-q*(x i/t*g i))^2 ≤ (48*q)^2 := by
  have main : (∑ i, (x i*a*g i-q*(x i/t*g i))^2)*t^2 ≤
      (∑ i, x i^2) * ((1/2:ℝ)*196608)^2 := by
    rw [sum_mul,sum_mul]
    apply sum_le_sum
    intro i _
    rw [← mul_pow,show (x i*a*g i-q*(x i/t*g i))*t = x i*((a*t-q)*g i) by
      field_simp,mul_pow]
    apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
    rw [← sq_abs,abs_mul,abs_sub_comm]
    exact pow_le_pow_left₀ (by positivity)
      (mul_le_mul round (hg i) (abs_nonneg _) (by norm_num)) _
  apply le_of_mul_le_mul_right _ (by positivity : 0<t^2)
  calc
    _ ≤ _ := main
    _ ≤ 32^2*t^2*((1/2:ℝ)*196608)^2 :=
      mul_le_mul_of_nonneg_right energy (sq_nonneg _)
    _ = (48*(65536:ℝ))^2*t^2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right
      (pow_le_pow_left₀ (by norm_num) (by linarith : (48:ℝ)*65536 ≤ 48*q) 2) (sq_nonneg _)

/--
id: F3434
from: [I0509, F3392, F3429, F3433, E03586, E03588]
keywords: [norm budget, numerator magnitude, integer extraction, guard]

No bound on the claimed quotient is used to bound the actual numerator.
-/
theorem bound (n v : NormHistory.Vec) (q : ℝ) (hq : 0 < q)
    (ok : ∑ i, (n i-q*v i)^2 ≤ (48*q)^2) (cap : ∀ i, |v i| ≤ 32*196608)
    (i : Fin 1024) : |n i| ≤ q*6291504 := by
  have h := (single_le_sum (f:=fun j => (n j-q*v j)^2)
    (fun _ _ => sq_nonneg _) (mem_univ i)).trans ok
  rw [← sq_abs (n i-q*v i)] at h
  have a := (sq_le_sq₀ (abs_nonneg _) (by positivity : 0 ≤ 48*q)).mp h
  have t := mul_le_mul_of_nonneg_left (cap i) hq.le
  rw [abs_le] at a ⊢
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left (le_abs_self (v i)) hq.le,
    mul_le_mul_of_nonneg_left (neg_le_abs (v i)) hq.le]

/--
id: F3435
from: [I0509, F3272, F3393, F3433, F3434, E03588]
keywords: [normalizer output, Euclidean bound, Gram cap, symmetric rounding]

Propagate the input budget through integer rounding, including even divisors.
-/
theorem downstream (n v y : NormHistory.Vec) (q : ℝ) (hq : 0 < q)
    (a : ∑ i, (n i-q*v i)^2 ≤ (48*q)^2)
    (b : ∀ i, |q*y i-n i| ≤ q/2) :
    DeltaEnergy.sq (fun i => y i-v i) ≤ 64^2 := by
  have h : (3*q^2)*DeltaEnergy.sq (fun i => y i-v i) ≤
      4*(∑ i, (n i-q*v i)^2)+∑ _i : Fin 1024, (12*(q/2)^2:ℝ) := by
    unfold DeltaEnergy.sq
    rw [mul_sum,mul_sum,← sum_add_distrib]
    apply sum_le_sum
    intro i _
    have w := pow_le_pow_left₀ (abs_nonneg _) (b i) 2
    rw [sq_abs] at w
    linarith [sq_nonneg ((n i-q*v i)-3*(q*y i-n i))]
  norm_num at h
  apply le_of_mul_le_mul_left _ (by positivity : 0 < 3*q^2)
  linarith

end
end Akita.ReverseScale
