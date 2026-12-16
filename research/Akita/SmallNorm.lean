import Akita.GuardedNorm
import Akita.RadiusDirection

/-! I0471. A single short remainder and a public low-degree gain expansion.
The product is kept as an integer until the last division. -/
namespace Akita.SmallNorm
open Finset

/--
id: F3222
from: [I0471, O0186, E03346]
keywords: [secondary field, single word, prime, Lucas certificate]

The smaller divisor admits the same cancellation criterion.
-/
theorem prime : Nat.Prime 65437 := by
  apply lucas_primality _ 6
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 65437 - 1 = 2*(2*(3*(7*(19*(41))))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 7),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 19),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 41)] at h
  rcases h with h|h|h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F3223
from: [I0471, O0186, E03346, E03347, E03350]
keywords: [RMSNorm, multiplier, high correction, integer square root, 128-bit]

Auxiliary modulus, integer width ceilings and a conservative room check.
-/
theorem widths :
    (572:ZMod 65437)^2 = -1 ∧ 65437 = 5+8*8179 ∧ 102^2 < 65437 ∧
    (128*65437*65536*127*196608:ℤ)^2 < 2^128 ∧
    (128*65437*2^28:ℤ)^2 < 2^128 ∧
    (64431*2^28+1:ℤ)*196608 + 2^27 < 2^63 ∧
    (102:ℤ)*2^40+65437*134479359 < 18446744073709551557 := by
  constructor
  · reduce_mod_char
  · norm_num

def nearest (p d : ℕ) := (Nat.sqrt ((2*p)^2/d) + 1)/2

/--
id: F3224
from: [I0471, E03343, E03347, E03350]
keywords: [integer square root, nearest rounding, reciprocal square root, public scalar]

Integer evaluation of a nearest nonnegative reciprocal-root multiple.
The target r is characterized by a nonnegative sign and a square.
-/
theorem roundScale (p d : ℕ) (hd : 0 < d) (r : ℝ) (hr : 0 ≤ r)
    (he : (d:ℝ)*r^2 = (p:ℝ)^2) : |(nearest p d:ℝ)-r| ≤ 1/2 := by
  let k := Nat.sqrt ((2*p)^2/d)
  have hk : k^2*d ≤ (2*p)^2 := (Nat.le_div_iff_mul_le hd).mp (Nat.sqrt_le' _)
  have hu : (2*p)^2 < (k+1)^2*d := (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_sqrt' _)
  have dp : 0 < (d:ℝ) := by positivity
  have low : (k:ℝ)^2*d ≤ (2*(p:ℝ))^2 := by exact_mod_cast hk
  have high : (2*(p:ℝ))^2 < ((k:ℝ)+1)^2*d := by exact_mod_cast hu
  have e : (2*(p:ℝ))^2 = (2*r)^2*d := by nlinarith [he]
  rw [e] at low high
  have kl : (k:ℝ) ≤ 2*r := by
    nlinarith [le_of_mul_le_mul_right low dp]
  have ku : 2*r < (k:ℝ)+1 := by
    nlinarith [lt_of_mul_lt_mul_right high dp.le]
  have a : k ≤ 2*nearest p d := by unfold nearest; unfold k; omega
  have b : 2*nearest p d ≤ k+1 := by unfold nearest; unfold k; omega
  have c : (k:ℝ) ≤ 2*nearest p d := by exact_mod_cast a
  have f : 2*(nearest p d:ℝ) ≤ (k:ℝ)+1 := by exact_mod_cast b
  rw [abs_le]
  constructor <;> linarith

/--
id: F3225
from: [I0471, E03346, E03347]
keywords: [dense coefficient, fixed point, public rounding, gain]

The second rounding in the dense variant costs at most half a unit
plus half a scalar tick times the magnitude of the gain.
-/
theorem dense (s a r g : ℝ)
    (hs : |s - 268435456*r| ≤ 1/2) (hg : |g| ≤ 196608)
    (ha : |268435456*a - s*g| ≤ 134217728) :
    |a-r*g| ≤ 20495/40960 := by
  have h := mul_le_mul hs hg (abs_nonneg _) (by norm_num)
  rw [←abs_mul] at h
  rw [abs_le] at ha h ⊢
  constructor <;> linarith

/--
id: F3226
from: [I0471, E03344, E03347, E03350]
keywords: [gain expansion, signed digits, nonadjacent form, rounding error]

The approximation cost is controlled by digit mass even when the shift
positions have large exponents.
-/
theorem expansion {T : Type*} (s : Finset T) (d t v : T → ℝ) (r : ℝ)
    (hv : ∀ i ∈ s, |v i - t i*r| ≤ 1/2) :
    |(∑ i ∈ s, d i*v i) - r * (∑ i ∈ s, d i*t i)| ≤ (∑ i ∈ s, |d i|)/2 := by
  rw [mul_sum, ←sum_sub_distrib, sum_div]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i hi
  rw [show d i*v i - r*(d i*t i) = d i*(v i-t i*r) by ring, abs_mul]
  have h := mul_le_mul_of_nonneg_left (hv i hi) (abs_nonneg (d i))
  linarith

/--
id: F3227
from: [I0471, E03346, E03350]
keywords: [sparse high offset, RMSNorm, error budget, low word]

Only the small signed low word multiplies the coefficient error.
The high adjustment costs half a unit per nonzero site.
-/
theorem offset (l h r g a b e : ℝ)
    (hl : |l| ≤ 32768) (ha : |a-r*g| ≤ e)
    (hb : |b-65536*h*r*g| ≤ 1/2) :
    |l*a+b - (l+65536*h)*r*g| ≤ 32768*e+1/2 := by
  have h1 := mul_le_mul hl ha (abs_nonneg _) (by norm_num)
  rw [←abs_mul] at h1
  rw [show l*a+b - (l+65536*h)*r*g = l*(a-r*g)+(b-65536*h*r*g) by ring]
  exact (abs_add_le ..).trans (add_le_add h1 hb)

/--
id: F3228
from: [I0471, F3225, F3226, F3227, E03350, E03351]
keywords: [single word, RMSNorm, uniform accuracy, nonadjacent form, dense coefficient]

With q=65437, use mass at most five for the sparse expansion.
The dense alternative has a smaller worst-case error.
-/
theorem precision (N V Y : ℝ) (hq : |65437*Y-N| ≤ 32718) :
    (|N-65437*V| ≤ 32768*(5/2)+1/2 → |Y-V| < 1.753) ∧
    (|N-65437*V| ≤ 32768*(20495/40960)+1/2 → |Y-V| < 0.751) := by
  rw [abs_le] at hq
  constructor <;> intro h <;> rw [abs_le] at h <;> rw [abs_lt] <;> constructor <;> linarith

/--
id: F3229
from: [I0471, F3227, E03346, E03350]
keywords: [RMSNorm, causal bound, integer lift, signed high correction]

An independent bound on the full numerator, even before dividing by q.
This uses the normalized real value bounded by 32 times the gain.
-/
theorem numerator (N z g : ℝ) (hz : |z| ≤ 32) (hg : |g| ≤ 196608)
    (hn : |N - 65437*(z*g)| ≤ 32768*(5/2)+1/2) : |N| < 420000000000 := by
  have h := mul_le_mul hz hg (abs_nonneg _) (by norm_num)
  rw [←abs_mul,abs_le] at h
  rw [abs_le] at hn
  rw [abs_lt]
  constructor <;> linarith

/--
id: F3230
from: [I0471, F3229, E03346, E03350]
keywords: [signed correction, range, weak opening, residual, nearest quotient]

The adjusted numerator is short independently of the decoded source.
After the lift the residual identifies the whole rounded result and
the honest output correction lies in the signed directory.
-/
theorem integer (N h R Y : ℤ) (hn : |N| < 420000000000) (hh : |h| ≤ 127)
    (hr : 0 ≤ R ∧ R < 65437) (eqn : N+32718-R = 65437*Y) :
    |N+32718-R-65437*65536*h| < 2^40 ∧
    Y = (N+32718)/65437 ∧ |65437*Y-N| ≤ 32718 ∧
    |(Y+32768)/65536| ≤ 127 := by
  simp only [abs_lt,abs_le] at *
  omega

/--
id: F3231
from: [I0471, E03350]
keywords: [separable expansion, multilinear evaluation, public coefficient, verifier]

The terminal of the prover's single public matrix can be evaluated
by the verifier through two sets of one-dimensional projections.
-/
theorem terminal {F I J T : Type*} [CommRing F] (s : Finset I) (t : Finset J) (w : Finset T)
    (p : I → F) (q : J → F) (r : I → T → F) (d : J → T → F) :
    (∑ i ∈ s, ∑ j ∈ t, p i*q j*(∑ k ∈ w, r i k*d j k)) =
    ∑ k ∈ w, (∑ i ∈ s, p i*r i k) * (∑ j ∈ t, q j*d j k) := by
  simp only [sum_mul]
  simp only [mul_sum]
  rw [sum_comm (s:=w)]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro k _
  ring

/--
id: F3232
from: [I0471, F0672, F3229, E03350]
keywords: [square root, RMSNorm, coordinate bound, real denominator]

The unrounded scalar normalized coordinate has magnitude at most 32
for any coordinate covered by the sum of squares.
-/
theorem normalized (x s r : ℝ) (hx : x^2 ≤ s) (hr : r^2 = 4*s+4295)
    (hp : 0 < r) : |64*x/r| ≤ 32 := by
  rw [abs_div, abs_of_pos hp, abs_mul, abs_of_pos (by norm_num : (0:ℝ)<64),
    div_le_iff₀ hp]
  have h : 2*|x| ≤ r := by
    by_contra! bad
    have h1 := pow_le_pow_left₀ hp.le bad.le 2
    rw [mul_pow, sq_abs] at h1
    linarith
  linarith

/--
id: F3233
from: [I0471, F3229, F3230, E03346, E03350]
keywords: [weak opening, numerator bound, residual, causal lift]

The room estimate also holds before integrality or an equation with Y.
-/
theorem before (N h R : ℤ) (hn : |N| < 420000000000) (hh : |h| ≤ 127)
    (hr : 0 ≤ R ∧ R < 65437) : |N+32718-R-65437*65536*h| < 2^40 := by
  simp only [abs_lt,abs_le] at *
  omega

end Akita.SmallNorm
