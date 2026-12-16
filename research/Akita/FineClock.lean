import Akita.ClockCarry
import Akita.GateReset

/-! I0421. Preserve slow forgetting with a high-precision fractional clock. -/
namespace Akita.FineClock
open Finset SharedDivisor RoundTie

abbrev F : ℤ := 2^59

/--
id: F2827
from: [I0421]
keywords: [mantissa, overflow, binary exponent, threshold, Akita]

The registered threshold of the learned mantissa suffices to test the high product bit.
-/
theorem marker (C T H b : ℤ) (hc : 32768 ≤ C ∧ C < 65536)
    (ht : 32768 ≤ T ∧ T < 65536)
    (reg : C*(H-1)<2^31 ∧ 2^31 ≤ C*H) (bit : b=0 ∨ b=1) :
    32769 ≤ H ∧ H ≤ 65536 ∧
      (low 65536 (T-H+65536*(1-b)) ↔ (b=1 ↔ 2^31 ≤ C*T)) := by
  have lo : 32769 ≤ H := by
    by_contra! bad
    have := mul_le_mul_of_nonneg_left (show H ≤ 32768 by omega) (show 0 ≤ C by omega)
    omega
  have hi : H ≤ 65536 := by
    by_contra! bad
    have := mul_le_mul_of_nonneg_left (show 65536 ≤ H-1 by omega) (show 0 ≤ C by omega)
    omega
  have test : 2^31 ≤ C*T ↔ H ≤ T := by
    constructor
    · intro h
      by_contra! bad
      have := mul_le_mul_of_nonneg_left (show T ≤ H-1 by omega) (show 0 ≤ C by omega)
      omega
    · intro h
      exact reg.2.trans (mul_le_mul_of_nonneg_left h (by omega))
  rw [test]
  unfold low
  omega

/--
id: F2828
from: [I0421, F0058]
keywords: [small mantissa, quotient, aligned remainder, modular lift, R16]

Short right shifts can round the table mantissa alone. The residual key is virtual.
-/
theorem shift (T U L q : ℤ) (ht : low 65536 T) (hu : low 65536 U)
    (hl : 0 < L) (hq : 0 < q) (mul : q*L=65536) :
    (∃ r, low 65536 r ∧ ((q*(T+L/2)-65536*U : ℤ) : ZMod P) = r) ↔
      U=(T+L/2)/L := by
  have a : q ≤ 65536 := by nlinarith
  have b : L ≤ 65536 := by nlinarith
  unfold low at *
  have e := mul_nonneg hq.le (show 0 ≤ T+L/2 by omega)
  have u := mul_le_mul a (show T+L/2 ≤ 2^17 by omega) (by omega) (by decide)
  have same : q*(T+L/2)-65536*U = q*(T+L/2-U*L) := by
    rw [← mul]
    ring
  have ok : 0 ≤ q*(T+L/2)-65536*U ∧ q*(T+L/2)-65536*U < 65536 ↔ U=(T+L/2)/L := by
    rw [same,show q*(T+L/2-U*L)<65536 ↔ T+L/2-U*L<L from by
      rw [← mul,mul_lt_mul_iff_right₀ hq],mul_nonneg_iff_of_pos_left hq]
    have g := Int.ediv_mul_le (T+L/2) hl.ne'
    have h := Int.lt_ediv_add_one_mul_self (T+L/2) hl
    constructor
    · rintro ⟨p,r⟩
      apply le_antisymm ((Int.le_ediv_iff_mul_le hl).mpr (by omega))
      have := (Int.ediv_lt_iff_lt_mul hl).mpr (show T+L/2 < (U+1)*L by nlinarith)
      omega
    · rintro rfl
      constructor <;> nlinarith
  rw [← ok]
  constructor
  · rintro ⟨r,w,s⟩
    have h := Parity.no_wrap (a:=q*(T+L/2)-65536*U) (b:=r) (p:=P) (M:=2^34)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) s
    omega
  · exact fun k => ⟨_,k,rfl⟩

/--
id: F2829
from: [I0421, F2827]
keywords: [clock tick, exponent sum, saturation, mantissa product]

At E≤2 the power is at most 2^31. At E=3 it is twice as large
and the product mark must be zero to use the unsaturated branch.
-/
theorem regular (C T s : ℤ) (hc : low 65536 C) (ht : low 65536 T)
    (hs : 0 ≤ s) (ok : s ≤ 2^31 ∨ (s=2^32 ∧ C*T<2^31)) :
    0 ≤ C*T*s ∧ C*T*s < 16*F := by
  unfold low at hc ht
  have pos := mul_nonneg hc.1 ht.1
  have cap := mul_le_mul (show C ≤ 65535 by omega) (show T ≤ 65535 by omega) ht.1 (by decide)
  refine ⟨mul_nonneg pos hs,?_⟩
  rcases ok with first | ⟨rfl,k⟩
  · exact (mul_le_mul cap first hs (by decide)).trans_lt (by decide)
  · unfold F
    omega

/--
id: F2830
from: [I0421]
keywords: [clock carry, phase, modular lift, one-sided range, quotient]

Both sides may exceed half the prime. Both are nonnegative and strictly below the prime.
-/
theorem lift (r d u j : ℤ) (hr : low F r) (hd : 0 ≤ d ∧ d ≤ 16*F)
    (hu : low F u) (hj : 0 ≤ j ∧ j ≤ 16) :
    (((r+d : ℤ) : ZMod P) = ((u+j*F : ℤ) : ZMod P)) ↔
      j = (r+d)/F ∧ u = (r+d)%F := by
  unfold low F at *
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub]
  constructor
  · intro h
    have e := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h (by norm_num [P] at *; omega)
    omega
  · rintro ⟨rfl,rfl⟩
    rw [show (r+d)%(2^59)+(r+d)/2^59*2^59-(r+d)=0 by omega]
    exact dvd_zero _

/--
id: F2831
from: [I0421]
keywords: [phase, short words, high bits, radix 65536]

Three full words and an eleven-bit top word give exactly the fractional range.
-/
theorem digits (x : ℤ) :
    low F x ↔ ∃ a b c d, low 65536 a ∧ low 65536 b ∧ low 65536 c ∧ low 2048 d ∧
      x=a+65536*b+2^32*c+2^48*d := by
  unfold low F
  constructor
  · intro h
    exact ⟨x%65536,x/65536%65536,x/2^32%65536,x/2^48,by omega⟩
  · rintro ⟨a,b,c,d,w,z,f,g,e⟩
    omega

/--
id: F2832
from: [I0421, F2681]
keywords: [prefix sum, virtual low digit, reverse projection, Akita]

The projected low words only require suffix sums of their row weights.
-/
theorem lowProjection {R : Type*} [CommRing R] {n : ℕ}
    (w d h : Fin n → R) (r : R) :
    ∑ t, w t*(r+(∑ i, if i ≤ t then d i else 0)-h t) =
      (∑ t, w t*(r-h t)) + ∑ i, d i*∑ t, if i ≤ t then w t else 0 := by
  have row (t : Fin n) : w t*(r+(∑ i, if i ≤ t then d i else 0)-h t) =
      w t*(r-h t)+∑ i, w t*(if i ≤ t then d i else 0) := by
    rw [← mul_sum]
    ring
  simp_rw [row]
  rw [sum_add_distrib,sum_comm (f:=fun t i => w t*(if i ≤ t then d i else 0))]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun t _ => by split <;> simp [mul_comm]

open Real

/--
id: F2833
from: [I0421]
keywords: [softplus, tails, logarithm, absolute error]

Softplus differs from its positive part by less than 2^(-46) on both tails.
-/
theorem tails (x : ℝ) (h : 32 ≤ |x|) :
    0 ≤ log (1+exp x) - max 0 x ∧ log (1+exp x) - max 0 x ≤ 1/2^46 := by
  have nz := exp_pos (-|x|)
  have e : log (1+exp x) - max 0 x = log (1+exp (-|x|)) := by
    rcases le_total x 0 with z | z
    · rw [abs_of_nonpos z, max_eq_left z, neg_neg, sub_zero]
    · rw [abs_of_nonneg z, max_eq_right z]
      have eq : 1+exp x = exp x * (1+exp (-x)) := by
        rw [mul_add, mul_one, ← exp_add, add_neg_cancel, exp_zero, add_comm]
      rw [eq,log_mul (exp_pos _).ne' (by positivity),log_exp]
      ring
  rw [e]
  refine ⟨log_nonneg (by linarith), ?_⟩
  have k : exp (-|x|) ≤ 1/2^46 := by
    have m : exp ((46 : ℕ) * log 2) = (2:ℝ)^46 := by
      rw [exp_nat_mul,exp_log (by norm_num)]
    rw [exp_neg, ← one_div, ← m]
    apply one_div_le_one_div_of_le (exp_pos _)
    rw [exp_le_exp]
    push_cast
    linarith [log_two_lt_d9]
  linarith [log_le_sub_one_of_pos (show 0 < 1+exp (-|x|) by positivity)]

/--
id: F2834
from: [I0421]
keywords: [normalized mantissa, nearest rounding, floor, relative error]

Certify either kind of positive mantissa from the local unit and the input scale.
-/
theorem mantissa (x t u : ℝ) (lo : 32768*u ≤ x) :
    (|t-x| ≤ u/2 → |t-x| ≤ x/65536) ∧ (t ≤ x → x < t+u → |t-x| ≤ x/32768) := by
  constructor
  · intro h
    linarith
  · intro h i
    rw [abs_le]
    constructor <;> linarith

/--
id: F2835
from: [I0421, F2833, F2834]
keywords: [softplus, clock rate, mantissa product, error propagation]

The approximation errors of two mantissas and the final shift admit one affine bound.
-/
theorem rate (c C t T z : ℝ) (hc : 0 ≤ c) (hh : 0 ≤ C ∧ C ≤ 512) (ht : 0 ≤ t)
    (ec : |C-c| ≤ c/65536) (et : |T-t| ≤ t/32768+1/2^46)
    (err : |z-C*T| ≤ 1/2^44) :
    |z-c*t| ≤ c*t/21000 + 1/2^36 := by
  have a : C ≤ c+c/65536 := by linarith [(abs_le.mp ec).2]
  rw [show z-c*t=z-C*T+(C*(T-t)+(C-c)*t) by ring]
  apply (abs_add_le _ _).trans
  apply (add_le_add err (abs_add_le _ _)).trans
  rw [abs_mul,abs_mul,abs_of_nonneg hh.1,abs_of_nonneg ht]
  linarith [mul_le_mul_of_nonneg_left et hh.1, mul_le_mul_of_nonneg_right ec ht,
    mul_le_mul_of_nonneg_right a ht, mul_nonneg hc ht, hh.2]

/--
id: F2836
from: [I0421, F2835, F2682]
keywords: [live interval, cumulative decay, fractional phase, renewals, absolute error]

Only increments below the cap need an error bound. The two endpoints use the same
cumulative history and their fractional phases may be arbitrary in the unit interval.
-/
theorem alive {n : ℕ} (z a : Fin n → ℝ) (ri rt k : ℝ)
    (len : n ≤ 2^20) (start : 0 ≤ ri) (last : rt < 1) (live : k ≤ 12)
    (ph : ∑ i, z i = k+rt-ri) (pos : ∀ i, 0 ≤ z i)
    (step : ∀ i, z i < 16 → |z i-a i| ≤ a i/21000+1/2^36) :
    (∀ i, z i < 16) ∧ |k+rt-ri-∑ i, a i| < 1/1500 := by
  have small (i : Fin n) : z i < 16 := by
    have w : z i ≤ ∑ j, z j := single_le_sum (f:=z) (fun j _ => pos j) (mem_univ _)
    linarith
  have b : |∑ i, (z i-a i)| ≤ ∑ i, (a i/21000+1/2^36) :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => step i (small i))
  rw [sum_sub_distrib, sum_add_distrib, ← sum_div, sum_const, nsmul_eq_mul,
    card_univ, Fintype.card_fin] at b
  have nn : (n:ℝ) ≤ 2^20 := by exact_mod_cast len
  rw [abs_le] at b
  refine ⟨small, abs_lt.mpr ?_⟩
  constructor <;> linarith

/--
id: F2837
from: [I0421, F2831]
keywords: [midpoint, mantissa, log clock, rounding]

If the target is at least 32, a half-unit mantissa error has relative size at most 1/64.
-/
theorem rounded (s t : ℝ) (h : 32 ≤ t) (rounding : |s-t| ≤ 1/2) :
    63/64 ≤ s/t ∧ s/t ≤ 65/64 := by
  have ht : 0 < t := by linarith
  rw [abs_le] at rounding
  rw [le_div_iff₀ ht,div_le_iff₀ ht]
  constructor <;> linarith

/--
id: F2838
from: [I0421, F2836]
keywords: [exponential, log drift, midpoint, live interval]

The two top-word midpoint errors and the drift together cost less than one part in a thousand.
-/
theorem phase (u v d : ℝ) (left : |u| ≤ 1/4096) (right : |v| ≤ 1/4096)
    (drift : |d| < 1/1500) :
    999/1000 ≤ exp ((u-v+d)*log 2) ∧ exp ((u-v+d)*log 2) ≤ 1001/1000 := by
  rw [abs_le] at left right
  rw [abs_lt] at drift
  have h : |u-v+d| ≤ 1/2048+1/1500 := by
    rw [abs_le]
    constructor <;> linarith
  have e : |(u-v+d)*log 2| ≤ 9/10000 := by
    rw [abs_mul,abs_of_nonneg (log_nonneg (show (1:ℝ) ≤ 2 by norm_num))]
    exact (mul_le_mul h log_two_lt_d9.le (log_nonneg (by norm_num)) (by norm_num)).trans
      (by norm_num)
  rw [abs_le] at e
  constructor
  · linarith [add_one_le_exp ((u-v+d)*log 2)]
  · exact (exp_le_exp.mpr e.2).trans
      ((exp_bound_div_one_sub_of_interval (by norm_num) (by norm_num)).trans (by norm_num))

/--
id: F2839
from: [I0421, F2837, F2838]
keywords: [forgetting, exponential decay, ratio, multiplicative error]

Multiplicative error on an individual surviving coefficient after including short rounding.
-/
theorem ratio (r s e : ℝ) (l : 63/64 ≤ r ∧ r ≤ 65/64)
    (h : 63/64 ≤ s ∧ s ≤ 65/64) (b : 999/1000 ≤ e ∧ e ≤ 1001/1000) :
    |r*e/s-1| ≤ 1/30 := by
  have hp : 0 < s := by linarith
  have a : 29/30 ≤ r*e/s := (le_div_iff₀ hp).mpr (by
    linarith [mul_le_mul l.1 b.1 (by norm_num) (show 0 ≤ r by linarith)])
  have u : r*e/s ≤ 31/30 := (div_le_iff₀ hp).mpr (by
    linarith [mul_le_mul l.2 b.2 (by linarith) (by norm_num)])
  rw [abs_le]
  constructor <;> linarith

/--
id: F2840
from: [I0421, F2684, F2839]
keywords: [decay coefficient, exponent shift, mantissa factorization]

Factor the ratio of clock weight to true retention without exponentiating the entire history.
Here d is true decay in bits minus the computed cumulative increment.
-/
theorem retention (s t ri rt k a u v : ℝ) (ht : 0 < t) :
    (s/t * exp (-k * log 2)) / exp (-a * log 2) =
      (s / (32*exp ((ri+u)*log 2))) * exp ((u-v+(a-(k+rt-ri)))*log 2) /
        (t / (32*exp ((rt+v)*log 2))) := by
  have equ : exp (-k * log 2) * exp ((ri+u)*log 2) =
      exp (-a * log 2) * exp ((u-v+(a-(k+rt-ri)))*log 2) * exp ((rt+v)*log 2) := by
    rw [← exp_add, ← exp_add, ← exp_add]
    congr 1
    ring
  field_simp
  rw [show -(k * log 2) = -k * log 2 by ring,
    show -(log 2 * a) = -a * log 2 by ring,
    mul_comm (log 2) (ri+u),mul_comm (log 2) (rt+v),mul_comm (log 2) (u-v+(a-(k+rt-ri)))]
  linear_combination s * equ

end Akita.FineClock
