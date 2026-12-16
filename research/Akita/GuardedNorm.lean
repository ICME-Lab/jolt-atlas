import Akita.DyadicLift
import Akita.Residue
import Akita.IntervalStride

/-! I0470. Plain range checks for the exact original Q10 normalizer.
The early weak quotient lift supplies an integer in the regular case. -/
namespace Akita.GuardedNorm
open SharedDivisor IntervalStride

private theorem factor : Nat.Prime 691337 := by
  apply lucas_primality _ 3
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 691337 - 1 = 2*(2*(2*(103*(839)))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 103),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 839)] at h
  rcases h with h|h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

private theorem factorLarge : Nat.Prime 200487731 := by
  apply lucas_primality _ 2
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 200487731 - 1 = 2*(5*(29*(691337))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 5),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 29),
    Nat.prime_dvd_prime_iff_eq hp factor] at h
  rcases h with h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F3213
from: [I0470, E03340]
keywords: [guarded divisor, Lucas certificate, auxiliary prime, Q10]

The multiplier 239 gives a prime three below the scaled divisor.
-/
theorem prime : Nat.Prime 4009754621 := by
  apply lucas_primality _ 2
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 4009754621 - 1 = 2*(2*(5*(200487731))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 5),
    Nat.prime_dvd_prime_iff_eq hp factorLarge] at h
  rcases h with h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F3214
from: [I0470, O0186, E03340]
keywords: [auxiliary prime, square root of minus one, weak product, room]

Profile envelope used for both exact guarded and unguarded stride division.
-/
theorem room :
    4009754621 = 239*2^24-3 ∧ 4009754621 = 5+8*501219327 ∧
    (1665295160:ZMod 4009754621)^2 = -1 ∧
    (102:ℤ)*2^57 + 2^32*134479359 < 18446744073709551557 := by
  refine ⟨by decide, by decide, ?_, by decide⟩
  reduce_mod_char

/--
id: F3215
from: [I0470, F0674, E03338]
keywords: [Q10, RMSNorm, state ceiling, reciprocal, normalization]

Charge only half a state unit per rounded reciprocal, even when the
registered gain is large.
-/
theorem sharpen (x s h q : ℤ) (cap : |x| ≤ 2^23) (hx : x^2 ≤ s) (hs : s ≤ 2^56)
    (hp : 0 < h) (root : h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2)
    (hq : q = (2^31+h)/(2*h)) : |x*q| ≤ 2^29 + 2^22 := by
  have b := (Residue.selfBound x s h q hx hs hp root hq).1
  have hn : 0 < 2*h := by omega
  have qge : 0 ≤ q := by rw [hq]; exact Int.ediv_nonneg (by omega) hn.le
  have qle : q*(2*h) ≤ 2^31+h := (Int.le_ediv_iff_mul_le hn).mp hq.le
  rw [abs_mul, abs_of_nonneg qge]
  apply le_of_mul_le_mul_right _ hp
  nlinarith only [b,mul_le_mul_of_nonneg_right qle (abs_nonneg x),
    mul_le_mul_of_nonneg_right cap hp.le]

/--
id: F3216
from: [I0470, F3215, E03338]
keywords: [normalization, gain ceiling, signed quotient, dyadic split]

Bounds for the original biased numerator and the honest high quotient.
-/
theorem raw (z g : ℤ) (hz : |z| ≤ 2^29 + 2^22) (hg : |g| ≤ 196608) :
    |z*g + 2^23| ≤ 541065216*|g| + 8388608 ∧
    |z*g + 2^23| < 2^47 ∧
    -32768 ≤ (z*g + 2^23) / 2^32 ∧ (z*g + 2^23) / 2^32 < 32768 := by
  have h := mul_le_mul_of_nonneg_right hz (abs_nonneg g)
  rw [←abs_mul] at h
  rw [abs_le] at h
  simp only [abs_le, abs_lt]
  omega

def cap (g : ℤ) : ℤ := 33*|g|+2
def stride (g : ℤ) : ℤ := (239*16777216-6*cap g-65536)/65535

/--
id: F3217
from: [I0470, F1749, E03340]
keywords: [overlapping digits, guard interval, scalar lookup, channel stride]

Two ordinary words cover the chosen inner interval in full.
Its endpoints imply the guard even after rounding the stride down.
-/
theorem guards (g a : ℤ) (hg : |g| ≤ 196608) :
    (enc 65536 65535 (stride g) (a-3*cap g) ↔
      3*cap g ≤ a ∧ a < 3*cap g+65536+65535*stride g) ∧
    (enc 65536 65535 (stride g) (a-3*cap g) →
      3*cap g ≤ a ∧ a < 239*16777216-3*cap g) := by
  have nonneg := abs_nonneg g
  have hc : 0 < stride g ∧ stride g ≤ 65536 := by unfold stride cap; omega
  rw [image _ _ _ _ (by decide) hc]
  unfold low stride cap
  omega

/--
id: F3218
from: [I0470, F3216, F3217, E03339, E03340]
keywords: [guard band, exact rounding, secondary prime, Q10, integer quotient]

For an integer Y the interval first bounds Y, then removes the perturbation.
No independent interval for Y is assumed.
-/
theorem exactOld (g N Y : ℤ) (hg : |g| ≤ 196608)
    (hn : |N| ≤ 541065216*|g| + 8388608)
    (check : enc 65536 65535 (stride g) (239*N-4009754621*Y-3*cap g)) :
    |Y| ≤ cap g ∧ N/16777216 = Y := by
  have h := (guards g _ hg).2 check
  clear check
  unfold cap at *
  rw [abs_le] at hn
  have nonneg := abs_nonneg g
  have b : -(33*|g|+2) ≤ Y ∧ Y ≤ 33*|g|+2 := by omega
  exact ⟨abs_le.mpr b, by omega⟩

/--
id: F3219
from: [I0470, F3214, F3216, E03340]
keywords: [sparse correction, signed low source, independent bound, lift]

The adjusted regular numerator only uses verified data. At an edge
the already decoded signed low word gives its own adjusted numerator.
-/
theorem adjusted (N h a y : ℤ) (hn : |N| < 2^47) (hh : |h| ≤ 127)
    (ha : 0 ≤ a ∧ a < 239*16777216) (hy : -32768 ≤ y ∧ y < 32768) :
    |239*N - 4009754621*65536*h - a| < 2^57 ∧
    |4009754621*y| < 2^57 := by
  simp only [abs_le, abs_lt] at *
  omega

/--
id: F3220
from: [I0470, F0058, E03340]
keywords: [guard edge, fallback, virtual lower digit, quotient, upper byte]

At a marked position use the two ordinary checks for the signed output
low and the remaining sixteen bits of the old residual.
-/
theorem edge (N h y a b : ℤ) (hn : |N| < 2^47) (hh : |h| ≤ 127)
    (hy : -32768 ≤ y ∧ y < 32768) (ha : 0 ≤ a ∧ a < 256) (hb : 0 ≤ b ∧ b < 65536)
    (check : (N : ZMod 18446744073709551557) =
      ((16777216*(y+65536*h)+65536*a+b:ℤ):ZMod 18446744073709551557)) :
    N/16777216 = y + 65536*h := by
  have h1 : |N| ≤ 2^48 := by omega
  have h2 : |16777216*(y+65536*h)+65536*a+b| ≤ 2^48 := by
    rw [abs_le] at hh ⊢
    omega
  have e := Parity.no_wrap h1 h2 (by decide) check
  omega

/--
id: F3221
from: [I0470, F1749, F3202, E03343]
keywords: [stride prime, RMSNorm, reciprocal precision, signed correction, two words]

The unguarded stride uses the entire two-word alphabet. Once the weak
lift has recovered an integer the new quotient rule is unambiguous.
-/
theorem changed (N h y a : ℤ) (hn : |N| < 2^55) (hh : |h| ≤ 127)
    (ha : enc 65536 65535 65531 a) (eqn : N - 4294639621 * (y+65536*h) = a) :
    |N - 4294639621*65536*h - a| < 2^57 ∧ N / 4294639621 = y+65536*h := by
  rw [image _ _ _ _ (by decide) (by decide)] at ha
  unfold low at ha
  simp only [abs_le, abs_lt] at *
  omega

end Akita.GuardedNorm
