import Akita.Fold59

/-! I0764. Supply exact wide products and the top carry of their sum. -/
namespace Akita.WideColumns
open ShortRebuild

def x0 (a b : ℕ) := low a * low b
def x1 (a b : ℕ) := high a * low b + high (x0 a b)
def x2 (a b : ℕ) := low a * high b + low (x1 a b)
def x3 (a b : ℕ) := high a * high b + high (x1 a b) + high (x2 a b)
def lowerWord (a b : ℕ) := low (x0 a b) + base * low (x2 a b)

/--
id: F5668
from: [I0764, F1292, E05392]
keywords: [unsigned product, 32-bit radix, mixed terms, exact reconstruction]

Splitting each intermediate at the radix preserves the exact product.
-/
theorem recover (a b : ℕ) : a*b = lowerWord a b + 2^64*x3 a b := by
  have split (i : ℕ) : low i + base * high i = i := Nat.mod_add_div i base
  calc
    a*b = (low a + base * high a)*(low b + base * high b) := by rw [split,split]
    _ = x0 a b + base*(high a*low b+low a*high b)+base*base*(high a*high b) := by
      unfold x0
      ring
    _ = low (x0 a b) + base*(x1 a b+low a*high b)+base*base*(high a*high b) := by
      conv_lhs => rw [← split (x0 a b)]
      unfold x1
      ring
    _ = low (x0 a b) + base*x2 a b + base*base*(high (x1 a b)+high a*high b) := by
      conv_lhs => rw [← split (x1 a b)]
      unfold x2
      ring
    _ = lowerWord a b + 2^64*x3 a b := by
      rw [← split (x2 a b)]
      unfold lowerWord x3 base
      ring

/--
id: F5669
from: [I0764, F5668]
keywords: [machine word, carry bound, multiply add, no overflow]

Each multiplication and the full final sum fit in a 64-bit word,
including the two carries added to the high product.
-/
theorem capacity (a b : ℕ) (ha : a < 2^64) (hb : b < 2^64) :
    x0 a b < 2^64 ∧ x1 a b < 2^64 ∧ x2 a b < 2^64 ∧
    lowerWord a b < 2^64 ∧ x3 a b < 2^64 := by
  have cap (u v : ℕ) (hu : u < base) (hv : v < base) :
      u*v ≤ (base-1)*(base-1) := Nat.mul_le_mul (by omega) (by omega)
  have h₀ := cap (low a) (low b) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  have h₁ := cap (high a) (low b) (by unfold high base; omega) (Nat.mod_lt _ (by decide))
  have h₂ := cap (low a) (high b) (Nat.mod_lt _ (by decide)) (by unfold high base; omega)
  have big : a*b < 2^128 := by
    have h := Nat.mul_le_mul (show a ≤ 2^64-1 by omega) (show b ≤ 2^64-1 by omega)
    omega
  rw [recover] at big
  unfold lowerWord x2 x1 x0 low high base at *
  omega

/--
id: F5670
from: [I0764, F5509, F5668, F5669]
keywords: [high carry, extension multiplication, modular sum, wide columns]

Adding the two products with carries across the two word boundaries
delivers the canonical residue used by the extension field.
-/
theorem combined (a b c d : ℕ)
    (ha : a < 2^64) (hb : b < 2^64) (hc : c < 2^64) (hd : d < 2^64) :
    let s := lowerWord a b + lowerWord c d
    let t := x3 a b + x3 c d + s / 2^64
    let l := s % 2^64
    let h := t % 2^64
    Fold59.finish (Fold59.body l h) (Fold59.charge l h (t/2^64)) =
      (a*b+c*d) % RoundTie.P := by
  intro s t l h
  obtain ⟨_,_,_,l₀,h₀⟩ := capacity a b ha hb
  obtain ⟨_,_,_,l₁,h₁⟩ := capacity c d hc hd
  have ab := recover a b
  have cd := recover c d
  unfold l h t s
  apply Fold59.exactPair <;> omega

end Akita.WideColumns
