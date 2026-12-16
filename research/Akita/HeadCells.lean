import Akita.OrbitDivisor
import Akita.RawHead

/-! I0476. A short table of squared intervals can select one good divisor
and one ordinary multiplier for an entire query or key. -/
namespace Akita.HeadCells
open SharedDivisor IntervalStride
abbrev P : ℕ := 18446744073709551557

/--
id: F3259
from: [I0476, F0058, F2806, F3253, E03375, E03376]
keywords: [energy interval, unsigned lift, field distance, canonical representative]

Even near the top of the field, two small distances certify the exact
interval. Lift their sum first. -/
theorem interval (R L U : ℤ) (hr : 0 ≤ R ∧ R < P) (hl : 0 ≤ L ∧ L ≤ U)
    (hu : U < P) (width : U-L < 2^57) :
    (∃ d e, low (2^57) d ∧ low (2^57) e ∧
      ((R-L : ℤ) : ZMod P) = d ∧ ((U-R : ℤ) : ZMod P) = e) ↔ L ≤ R ∧ R ≤ U := by
  constructor
  · rintro ⟨d,e,hd,he,h1,h2⟩
    unfold low at hd he
    have sum : ((U-L : ℤ):ZMod P) = ((d+e : ℤ):ZMod P) := by
      rw [show U-L = R-L+(U-R) by ring,Int.cast_add,h1,h2,Int.cast_add]
    have s := Parity.no_wrap (M:=2^58) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) sum
    have h := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp h1
    have t : d-(R-L) = 0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h (by omega)
    omega
  · rintro ⟨l,u⟩
    refine ⟨R-L,U-R,?_,?_,rfl,rfl⟩ <;> unfold low <;> omega

/--
id: F3260
from: [I0476, F3252, F3259, E03375, E03380]
keywords: [energy upper endpoint, coordinate scaling, head multiplier, raw projection]

Checking only the upper endpoint of a cell bounds the magnitude of each
scaled raw coordinate. -/
theorem axis (x m q t R U : ℤ) (hq : 0 < q) (ht : 0 < t)
    (hx : x^2 ≤ R) (hu : R ≤ U) (cell : (720*m)^2*U ≤ (q*t)^2) :
    720*m*|x| ≤ q*t := by
  have h := (mul_le_mul_of_nonneg_left (hx.trans hu) (sq_nonneg (720*m))).trans cell
  have a : (720*m*|x|)^2 ≤ (q*t)^2 := by rw [mul_pow,sq_abs]; exact h
  nlinarith only [a, mul_pos hq ht]

/--
id: F3261
from: [I0476, F3260, E03380]
keywords: [QK head, signed coefficient, rotation, short numerator, code radius]

Two terms of the row-scaled rotation stay small without storing a low
or high word of the first projection. -/
theorem bound (x y A C m q t R U : ℤ) (hm : 0 ≤ m) (hq : 0 < q) (ht : 0 < t)
    (hx : x^2 ≤ R) (hy : y^2 ≤ R) (hu : R ≤ U)
    (cell : (720*m)^2*U ≤ (q*t)^2) (ha : |A| * t ≤ 1200000) (hc : |C| * t ≤ 1200000) :
    |m*(A*x+C*y)| ≤ 3334*q := by
  have single (X B : ℤ) (px : X^2 ≤ R) (pb : |B| * t ≤ 1200000) :
      720*|m*(B*X)| ≤ 1200000*q := by
    have a := mul_le_mul_of_nonneg_right (axis X m q t R U hq ht px hu cell) (abs_nonneg B)
    have b := mul_le_mul_of_nonneg_left pb hq.le
    rw [abs_mul,abs_of_nonneg hm,abs_mul]
    linarith
  rw [mul_add]
  apply (abs_add_le _ _).trans
  linarith [single x A hx ha,single y C hy hc]

/--
id: F3262
from: [I0476, F1749, F3240, F3258, F3261, E03376, E03380]
keywords: [stride, two digits, weak product, adjusted numerator, Akita]

The two untyped range digits and numerator estimate give the needed
budget before integrality of the output has been established. -/
theorem before (N r c q : ℤ) (hc : 32768 ≤ c ∧ c ≤ 65536)
    (eqn : q = 65536+c*65535) (hi : q ≤ 4294639621)
    (hn : |N| ≤ 3334*q) (encR : enc 65536 65535 c r) :
    low q r ∧ |N+q/2-r| ≤ 3335*q ∧ |N+q/2-r| ≤ 2^44 ∧ 102^2 < q ∧
      102*2^44+q*1108343775 < P := by
  rw [IntervalStride.image _ _ _ _ (by decide) (by omega),←eqn] at encR
  refine ⟨encR,?_⟩
  unfold low at encR
  simp only [abs_le] at hn ⊢
  unfold P
  omega

/--
id: F3263
from: [I0476, F0049, F3201, F3258, F3262, E03380]
keywords: [signed source, quotient recovery, Euclidean division, exact rounding, application witness]

Given divisibility from the orbit, the field source is exactly the
prescribed rounded head output, within the honest signed alphabet. -/
theorem recover (N r : ℤ) (q : ℕ) (u : ZMod P) (pos : 0 < q) (top : q < P)
    (hr : low q r) (hn : |N+(q:ℤ)/2-r| ≤ 3335*(q:ℤ))
    (div : (q:ℤ) ∣ N+(q:ℤ)/2-r)
    (eqn : ((N+(q:ℤ)/2-r : ℤ):ZMod P) = (q:ZMod P)*u) :
    let y := (N+(q:ℤ)/2)/(q:ℤ)
    u = (y:ZMod P) ∧ |y| ≤ 3335 := by
  letI : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
  have nz : (q:ZMod P) ≠ 0 := by
    intro e
    have h := ZMod.val_natCast_of_lt top
    rw [e,ZMod.val_zero] at h
    omega
  rw [mul_comm 3335] at hn
  obtain ⟨a,h,hu,ha⟩ := WeakDivision.recover q pos nz _ 3335 u hn div eqn
  have eq : N+(q:ℤ)/2 = r+(q:ℤ)*a := by omega
  dsimp
  rw [eq,Int.add_mul_ediv_left _ _ (by omega),Int.ediv_eq_zero_of_lt hr.1 hr.2,zero_add]
  exact ⟨hu,ha⟩

end Akita.HeadCells
