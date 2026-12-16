import Akita.FineClock

/-! I0422. Two words of clock phase. -/
namespace Akita.CompactClock
open SharedDivisor RoundTie Finset

abbrev F : ℤ := 2^32
abbrev S : ℤ := 2^31

/--
id: F2841
from: [I0422, F2830, E02931]
keywords: [aligned shift, clock carry, modular alias, counterexample]

A 32-bit alignment accepts a false carry at zero initial phase.
C and T are both 32768, the shift is one and the true increment is 2^29.
-/
theorem wideAlias :
    low F (2^29) ∧ low F (2^31-59) ∧
    (((2^31*32768*32768+2^31 : ℤ) : ZMod P) =
      ((F*(2^29+F)+(2^31-59) : ℤ) : ZMod P)) ∧
    2^29+F ≠ (32768*32768+1)/2 := by
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub]
  unfold low
  decide

/--
id: F2842
from: [I0422, F2841]
keywords: [one-sided lift, modular equality, fractional clock, virtual quotient]

At 31-bit alignment only the right side can exceed the prime and then by at most 58.
-/
theorem lift (x r u j a : ℤ) (num : 59 ≤ x ∧ x ≤ 2^62)
    (hr : low F r) (hu : low F u) (carry : 0 ≤ j ∧ j ≤ 1) (rem : low S a) :
    (((x : ℤ) : ZMod P) = ((S*(u-r+j*F)+a : ℤ) : ZMod P)) ↔
      x = S*(u-r+j*F)+a := by
  refine ⟨fun h => ?_, fun e => by rw [e]⟩
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at h
  unfold low F S at *
  have := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h (by norm_num [P] at *; omega)
  omega

/--
id: F2843
from: [I0422, F2827]
keywords: [mantissa product, aligned numerator, shift schedule]

The normalized pair meets the numerator allowance at all right shifts from 1 through 31.
-/
theorem bounds (C T q : ℤ) (hc : low 65536 C) (ht : low 65536 T)
    (hq : 1 ≤ q ∧ q ≤ 2^30) :
    59 ≤ q*(C*T)+2^30 ∧ q*(C*T)+2^30 ≤ 2^62 := by
  unfold low at hc ht
  have pos := mul_nonneg hc.1 ht.1
  have cap := mul_le_mul (show C ≤ 65535 by omega) (show T ≤ 65535 by omega) ht.1 (by decide)
  have := mul_le_mul hq.2 cap pos (by decide)
  have := mul_nonneg (show 0 ≤ q by omega) pos
  omega

/--
id: F2844
from: [I0422, F2828, F2842, F2843]
keywords: [right shift, nearest rounding, virtual quotient, fractional clock, carry]

The checked residual uniquely fixes the increment even without an independent range test on it.
-/
theorem shift (C T q L r u j : ℤ) (hc : low 65536 C) (ht : low 65536 T)
    (hq : 1 ≤ q ∧ q ≤ 2^30) (hp : 0 < L) (pair : q*L=S) (even : q*(L/2)=2^30)
    (hr : low F r) (hu : low F u) (carry : 0 ≤ j ∧ j ≤ 1) :
    (∃ a, low S a ∧ (((q*(C*T)+2^30 : ℤ) : ZMod P) = ((S*(u-r+j*F)+a : ℤ) : ZMod P))) ↔
      u-r+j*F = (C*T+L/2)/L := by
  let m := u-r+j*F
  let n := C*T+L/2
  let x := q*(C*T)+2^30
  have hq' : 0 < q := by omega
  have eq : x-S*m = q*(n-m*L) := by
    unfold x n
    rw [← pair,← even]
    ring
  have test : low S (x-S*m) ↔ m=n/L := by
    unfold low
    rw [eq,show q*(n-m*L)<S ↔ n-m*L<L from by
      rw [← pair,mul_lt_mul_iff_right₀ hq'],mul_nonneg_iff_of_pos_left hq']
    have g := Int.ediv_mul_le n hp.ne'
    have h := Int.lt_ediv_add_one_mul_self n hp
    constructor
    · rintro ⟨a,b⟩
      apply le_antisymm ((Int.le_ediv_iff_mul_le hp).mpr (by omega))
      have := (Int.ediv_lt_iff_lt_mul hp).mpr (show n < (m+1)*L by nlinarith)
      omega
    · intro f
      rw [f]
      constructor <;> nlinarith
  change _ ↔ m=n/L
  rw [← test]
  constructor
  · rintro ⟨a,h,b⟩
    have c : x=S*m+a := (lift _ _ _ _ _ (bounds C T q hc ht hq) hr hu carry h).mp b
    rwa [show x-S*m=a by omega]
  · intro h
    refine ⟨_,h,?_⟩
    exact (lift _ _ _ _ _ (bounds C T q hc ht hq) hr hu carry h).mpr
      (show x=S*m+(x-S*m) by ring)

/--
id: F2845
from: [I0422, F2827]
keywords: [mantissa product, threshold, tiny increment, rounding]

The same mark handles shift 32. All still smaller rates round to zero.
-/
theorem tiny (p m : ℤ) (hp : low F p) (bit : m=0 ∨ m=1) (ok : m=1 ↔ 2^31 ≤ p) :
    (p+F/2)/F=m ∧ ∀ d : ℤ, 2*F ≤ d → (p+d/2)/d=0 := by
  unfold low F at *
  refine ⟨by omega, fun d h => ?_⟩
  exact Int.ediv_eq_zero_of_lt (by omega) (by omega)

/--
id: F2846
from: [I0422, F2830, F0058]
keywords: [exact branch, clock jump, quotient, phase]

Exact branches lift at the smaller scale. An integer increment through sixteen bits of decay
is admissible, including the cap and the direct mark case.
-/
theorem exactBranch (r d u j : ℤ) (hr : low F r) (hd : 0 ≤ d ∧ d ≤ 16*F)
    (hu : low F u) (hj : 0 ≤ j ∧ j ≤ 16) :
    (((r+d : ℤ) : ZMod P) = ((u+j*F : ℤ) : ZMod P)) ↔
      j = (r+d)/F ∧ u = (r+d)%F := by
  unfold low F at *
  constructor
  · intro h
    have e := Parity.no_wrap (a:=r+d) (b:=u+j*2^32) (p:=P) (M:=2^37)
      (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) h
    omega
  · rintro ⟨rfl,rfl⟩
    congr 1
    omega

/--
id: F2847
from: [I0422, F2844, F2845]
keywords: [right shift, completeness, clock carry]

A rounded nonnegative increment of at most one full phase needs at most one carry.
-/
theorem carry (p L r : ℤ) (hp : low F p) (hl : 0 < L) (hr : low F r) :
    let m := (p+L/2)/L
    0 ≤ m ∧ m < F ∧ low F ((m+r)%F) ∧ 0 ≤ (m+r)/F ∧ (m+r)/F ≤ 1 ∧
      (m+r)%F-r+(m+r)/F*F=m := by
  unfold low F at *
  have a : 0 ≤ (p+L/2)/L := Int.ediv_nonneg (by omega) hl.le
  have b : (p+L/2)/L < 2^32 := by
    apply (Int.ediv_lt_iff_lt_mul hl).mpr
    omega
  dsimp
  omega

/--
id: F2848
from: [I0422, F2842, F2844]
keywords: [range proof, virtual low digit, aligned residual, fractional clock]

The aligned residual uses one high source and one low lookup. The full phase uses two words.
-/
theorem words (x y : ℤ) :
    (low S x ↔ ∃ h, low 32768 h ∧ low 65536 (x-65536*h)) ∧
    (low F y ↔ ∃ a b, low 65536 a ∧ low 65536 b ∧ y=a+65536*b) := by
  unfold low S F
  constructor
  · constructor
    · exact fun _ => ⟨x/65536,by omega⟩
    · rintro ⟨h,p,q⟩
      omega
  · constructor
    · exact fun _ => ⟨y%65536,y/65536,by omega⟩
    · rintro ⟨a,b,p,q,r⟩
      omega

/--
id: F2849
from: [I0422, F2835, F2844]
keywords: [increment, approximate logarithm, additive error, fractional clock]

Rounding the final product to 32 fractional bits adds at most 2^(-33).
-/
theorem rate (c C t T z : ℝ) (hc : 0 ≤ c) (hh : 0 ≤ C ∧ C ≤ 512) (ht : 0 ≤ t)
    (ec : |C-c| ≤ c/65536) (et : |T-t| ≤ t/32768+1/2^46)
    (err : |z-C*T| ≤ 1/2^33) :
    |z-c*t| ≤ c*t/21000 + 1/2^36 + 1/2^33 := by
  have h := FineClock.rate c C t T (C*T) hc hh ht ec et (by norm_num)
  rw [show z-c*t=z-C*T+(C*T-c*t) by ring]
  exact (abs_add_le _ _).trans ((add_le_add err h).trans (by linarith))

/--
id: F2850
from: [I0422, F2836, F2849]
keywords: [live interval, cumulative decay, fractional phase, error]

The shorter clock still keeps absolute drift below 1/1300 on each live interval.
-/
theorem alive {n : ℕ} (z a : Fin n → ℝ) (ri rt k : ℝ)
    (len : n ≤ 2^20) (start : 0 ≤ ri) (last : rt < 1) (live : k ≤ 12)
    (ph : ∑ i, z i = k+rt-ri) (pos : ∀ i, 0 ≤ z i)
    (step : ∀ i, z i < 16 → |z i-a i| ≤ a i/21000+(1/2^36+1/2^33)) :
    (∀ i, z i < 16) ∧ |k+rt-ri-∑ i, a i| < 1/1300 := by
  have small (i : Fin n) : z i < 16 := by
    have w : z i ≤ ∑ j, z j := single_le_sum (f:=z) (fun j _ => pos j) (mem_univ _)
    linarith
  have b : |∑ i, (z i-a i)| ≤ ∑ i, (a i/21000+(1/2^36+1/2^33)) :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => step i (small i))
  rw [sum_sub_distrib, sum_add_distrib, ← sum_div, sum_const, nsmul_eq_mul,
    card_univ, Fintype.card_fin] at b
  have nn : (n:ℝ) ≤ 2^20 := by exact_mod_cast len
  rw [abs_le] at b
  refine ⟨small, abs_lt.mpr ?_⟩
  constructor <;> linarith

open Real

/--
id: F2851
from: [I0422, F2838, F2850]
keywords: [exponential correction, phase midpoint, cumulative drift]

The same multiplicative allowance holds after the drift increase.
-/
theorem phase (u v d : ℝ) (left : |u| ≤ 1/4096) (right : |v| ≤ 1/4096)
    (drift : |d| < 1/1300) :
    999/1000 ≤ exp ((u-v+d)*log 2) ∧ exp ((u-v+d)*log 2) ≤ 1001/1000 := by
  rw [abs_le] at left right
  rw [abs_lt] at drift
  have h : |u-v+d| ≤ 1/2048+1/1300 := by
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
id: F2852
from: [I0422, F2837, F2839, F2840, F2851]
keywords: [retention, short clock, surviving coefficient, relative error]

Bound one entire retained coefficient at the new drift allowance, including mantissa rounding.
-/
theorem retained (s t ri rt k a u v : ℝ) (ht : 0 < t)
    (left : |u| ≤ 1/4096) (right : |v| ≤ 1/4096)
    (lpos : 0 ≤ ri+u) (rpos : 0 ≤ rt+v)
    (start : |s-32*exp ((ri+u)*log 2)| ≤ 1/2)
    (last : |t-32*exp ((rt+v)*log 2)| ≤ 1/2)
    (drift : |k+rt-ri-a| < 1/1300) :
    |(s/t * exp (-k*log 2)) / exp (-a*log 2)-1| ≤ 1/30 := by
  have lo (x : ℝ) (h : 0 ≤ x) : 32 ≤ 32 * exp (x * log 2) := by
    have := one_le_exp (mul_nonneg h (log_nonneg (show (1:ℝ) ≤ 2 by norm_num)))
    linarith
  rw [FineClock.retention _ _ ri rt _ _ u v ht]
  exact FineClock.ratio _ _ _ (FineClock.rounded _ _ (lo _ lpos) start)
    (FineClock.rounded _ _ (lo _ rpos) last)
    (phase _ _ _ left right (by rwa [abs_sub_comm]))

end Akita.CompactClock
