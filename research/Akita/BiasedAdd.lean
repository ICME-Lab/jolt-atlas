import Akita.WideColumns

/-! I0764. Specialize the final carry rule to two canonical addends. -/
namespace Akita.BiasedAdd
open RoundTie ShortRebuild

def result (a b : ℕ) :=
  let s := (a + (b+59)) % 2^64
  if s < a then s else s-59

/--
id: F5679
from: [I0764, F1297, F5508, E05397]
keywords: [single carry, canonical addition, pseudo-Mersenne prime, pre-bias]

For two canonical operands b+59 fits in a word. Only the carry
of the biased sum needs testing, and its no-carry branch can
subtract 59 without underflow.
-/
theorem exactAdd (a b : ℕ) (ha : a<P) (hb : b<P) :
    b+59 < 2^64 ∧ result a b = plus a b ∧
    ((a+(b+59))%2^64 ≥ a → (a+(b+59))%2^64 ≥ 59) := by
  rw [correction a b ha hb]
  unfold result P at *
  by_cases small : a+b < 18446744073709551557
  · rw [Nat.mod_eq_of_lt small,
      Nat.mod_eq_of_lt (show a+(b+59)<2^64 by omega)]
    dsimp only
    split <;> omega
  rw [Nat.mod_eq_sub_mod (show 18446744073709551557 ≤ a+b by omega),
    Nat.mod_eq_of_lt (show a+b-18446744073709551557 < 18446744073709551557 by omega),
    Nat.mod_eq_sub_mod (show 2^64 ≤ a+(b+59) by omega),
    Nat.mod_eq_of_lt (show a+(b+59)-2^64 < 2^64 by omega)]
  dsimp only
  split <;> omega

end Akita.BiasedAdd
