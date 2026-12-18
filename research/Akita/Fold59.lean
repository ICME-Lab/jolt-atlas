import Akita.ShortRebuild

/-! I0732. Fold a sum of full-width products in two 32-bit columns.
All naturals describe unsigned registers or exact totals. -/
namespace Akita.Fold59
open RoundTie ShortRebuild

def col0 (l h : ℕ) := low l + 59 * low h
def col1 (l h : ℕ) := high l + 59 * high h + high (col0 l h)
def body (l h : ℕ) := low (col0 l h) + base * low (col1 l h)
def charge (l h c : ℕ) := 59 * (high (col1 l h) + 1) + 3481 * c
def finish (r d : ℕ) :=
  let w := (r + d) % 2^64
  if w < r then w else w-59

/--
id: F5507
from: [I0732, F1295, F1296, E05248]
keywords: [binary carry, two columns, pseudo-Mersenne prime, signed reduction]

The final correction fits in 13 bits, even for arbitrary unsigned
limbs. The decomposition includes one extra modulus in the bias.
-/
theorem columns (l h c : ℕ) (hl : l < 2^64) (hh : h < 2^64) (hc : c ≤ 1) :
    col0 l h < 2^38 ∧ col1 l h < 2^38 ∧ body l h < 2^64 ∧
    59 ≤ charge l h c ∧ charge l h c ≤ 7021 ∧
    l + 2^64*h + 2^128*c + 59 =
       body l h + charge l h c + P*(h + high (col1 l h) + (2^64+59)*c) := by
  unfold body charge col1 col0 high low base P
  omega

/--
id: F5508
from: [I0732, F1297, E05248]
keywords: [wrapped addition, canonical cut, unsigned reduction, final carry]

An arbitrary low word need not already be canonical. A bias inside
the last correction detects both the carry and the final cut.
-/
theorem biased (r d : ℕ) (hr : r < 2^64) (hd : 59 ≤ d) (hs : d ≤ 7021) :
    finish r d = (r+d-59)%P := by
  unfold finish P
  dsimp only
  by_cases he : r+d < 2^64
  · rw [Nat.mod_eq_of_lt he, Nat.mod_eq_of_lt (show r+d-59 < 18446744073709551557 by omega)]
    split <;> omega
  · rw [Nat.mod_eq_sub_mod (show 2^64 ≤ r+d by omega),
      Nat.mod_eq_of_lt (show r+d-2^64 < 2^64 by omega),
      Nat.mod_eq_sub_mod (show 18446744073709551557 ≤ r+d-59 by omega),
      Nat.mod_eq_of_lt (show r+d-59-18446744073709551557 < 18446744073709551557 by omega)]
    split <;> omega

/--
id: F5509
from: [I0732, F5507, F5508]
keywords: [double product, 129 bits, quadratic extension, reduction, canonical remainder]

Two arbitrary 128-bit words are admissible. Only their exact sum
and its three machine limbs enter this reduction.
-/
theorem exactPair (a b l h c : ℕ) (ha : a < 2^128) (hb : b < 2^128)
    (hl : l < 2^64) (hh : h < 2^64) (sum : a+b = l+2^64*h+2^128*c) :
    finish (body l h) (charge l h c) = (a+b)%P := by
  obtain ⟨_,_,hr,hd,hs,eq⟩ := columns l h c hl hh (by omega)
  have e : a+b = (body l h + charge l h c - 59) +
      P*(h + high (col1 l h) + (2^64+59)*c) := by omega
  rw [biased _ _ hr hd hs, e, Nat.add_mul_mod_self_left]

end Akita.Fold59
