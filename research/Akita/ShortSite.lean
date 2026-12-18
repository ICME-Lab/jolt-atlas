import Akita.Fold59
import Akita.GateLanes

/-! I0769. Never reorder the key or weight array. Sorting applies
only to the two terms of the first fraction. -/
namespace Akita.ShortSite
open Fold59 ShortRebuild RoundTie

/--
id: F5726
from: [I0769, F5585, E05435]
keywords: [fraction merge, adjacent lanes, cross term, product leaf]

The two exchanges are sufficient for all three output coordinates.
Here x and y are the original denominators in input order.
-/
theorem lanes {F : Type*} [CommRing F] (a b x y : F) :
    (a*y+b*x, y*x, a*b) = (a*y+x*b, x*y, b*a) := by
  simp only [mul_comm b x,mul_comm y x,mul_comm b a]

/--
id: F5727
from: [I0769, F5726, E05436]
keywords: [ordered gaps, common pole, short correction, structured triangle]

After ordering by integer key, the denominator and numerator
share a factor. The correction uses the weight at the higher key.
-/
theorem common {F : Type*} [CommRing F] (a b z : F) (l h : ℕ) (order : l ≤ h) :
    (a*(z-h)+(z-l)*b,(z-l)*(z-h)) =
      ((a+b)*(z-h)+((h-l:ℕ):F)*b,(z-h)*(z-l)) := by
  rw [Nat.cast_sub order]
  apply Prod.ext <;> dsimp <;> ring

/--
id: F5728
from: [I0769, F5508, F1297]
keywords: [biased reduction, correction cap, pseudo Mersenne prime, noncanonical low word]

The final branch in F5508 also works for corrections up to the
entire modulus. A single reduction still suffices.
-/
theorem cut (r d : ℕ) (hr : r < 2^64) (hd : 59 ≤ d) (hs : d ≤ P) :
    finish r d = (r+d-59)%P := by
  unfold finish
  dsimp only
  unfold P at *
  by_cases he : r+d < 2^64
  · rw [Nat.mod_eq_of_lt he, Nat.mod_eq_of_lt (show r+d-59 < 18446744073709551557 by omega)]
    split <;> omega
  · rw [Nat.mod_eq_sub_mod (show 2^64 ≤ r+d by omega),
      Nat.mod_eq_of_lt (show r+d-2^64 < 2^64 by omega),
      Nat.mod_eq_sub_mod (show 18446744073709551557 ≤ r+d-59 by omega),
      Nat.mod_eq_of_lt (show r+d-59-18446744073709551557 < 18446744073709551557 by omega)]
    split <;> omega

def first (x k : ℕ) := low x*k
def second (x k : ℕ) := high x*k + high (first x k)
def word (x k : ℕ) := low (first x k)+base*low (second x k)
def extra (x k : ℕ) := 59*(high (second x k)+1)

/--
id: F5729
from: [I0769, F1295, F5507, E05436]
keywords: [short scalar, limb width, unsigned product, 26 bit, 32 bit]

Two 32-by-32 products and one carry are exact. The correction
fits in 38 bits generally and in 32 bits on all word-pair sums.
-/
theorem sizes (x k : ℕ) (hx : x < 2^64) (hk : k < 2^32) :
    first x k < 2^64 ∧ second x k < 2^64 ∧ word x k < 2^64 ∧
    59 ≤ extra x k ∧ extra x k < 2^38 ∧ (k < 2^26 → extra x k < 2^32) := by
  have a : low x ≤ 2^32-1 := by unfold low base; omega
  have b : high x ≤ 2^32-1 := by unfold high base; omega
  have t := Nat.mul_le_mul a (show k ≤ 2^32-1 by omega)
  have u := Nat.mul_le_mul b (show k ≤ 2^32-1 by omega)
  have small (h : k < 2^26) := Nat.mul_le_mul b (show k ≤ 2^26-1 by omega)
  unfold word extra second first
  unfold low high base at *
  refine ⟨by omega,by omega,by omega,by omega,by omega,?_⟩
  intro h
  specialize small h
  omega

/--
id: F5730
from: [I0769, F5728, F5729, F1296]
keywords: [signed scale, modular word, two half products, Akita]

The biased result is canonical for every unsigned 64-bit input,
even if the coefficient supplied for negative zero is p.
-/
theorem scale (x k : ℕ) (hx : x < 2^64) (hk : k < 2^32) :
    finish (word x k) (extra x k) = x*k%P := by
  obtain ⟨_,_,hr,hd,hc,_⟩ := sizes x k hx hk
  have split : low x+base*high x=x := Nat.mod_add_div x base
  have form : x*k=first x k+base*(high x*k) := by
    calc
      x*k = (low x+base*high x)*k := by rw [split]
      _ = _ := by unfold first; ring
  have eq : x*k = word x k+extra x k-59 + P*high (second x k) := by
    unfold word extra second
    unfold low high base P at *
    omega
  rw [cut _ _ hr hd (by unfold P; omega),eq,Nat.add_mul_mod_self_left]

/--
id: F5731
from: [I0769, F5730]
keywords: [signed scalar, INT32_MIN, zero representative, sign transfer]

Negating a canonical coefficient and multiplying by the unsigned
magnitude also covers the minimum signed input.
-/
theorem signed (x k : ℕ) (hx : x < P) (hk : k ≤ 2^31) :
    P-x < 2^64 ∧ k < 2^32 ∧
    finish (word (P-x) k) (extra (P-x) k) = (P-x)*k%P ∧
    (((P-x : ℕ) : ZMod P)*k) = x*(-(k:ZMod P)) := by
  have a : P-x < 2^64 := by unfold P; omega
  refine ⟨a,by omega,scale _ _ a (by omega),?_⟩
  rw [Nat.cast_sub hx.le,ZMod.natCast_self]
  simp

end Akita.ShortSite
