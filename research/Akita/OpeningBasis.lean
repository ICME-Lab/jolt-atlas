import Akita.Columns
import Akita.DigitTree

/-! Counts for full field elements and *logical* quartic leaves.
They do not give operation counts for an optimized implementation. -/
namespace Akita.OpeningBasis

def p : ℕ := 2^64-59
def limbs (b : ℕ) := (64+b-1)/b
def leaves (b : ℕ) := 2^(b-3)
def slots (b : ℕ) := limbs b * leaves b

/--
id: F0441
from: [I0121]
keywords: [opening basis, digit width, limb capacity]

Capacities just below and at the full-width limb count straddle the number of field values.
-/
theorem tight (b : ℕ) (lo : 3 ≤ b) (hi : b ≤ 6) :
    (2^b)^(limbs b - 1) < p ∧ p ≤ (2^b)^(limbs b) := by
  interval_cases b <;> decide

/--
id: F0442
from: [I0121, F0441]
keywords: [opening basis, digit width, injective encoding]

An injective code for every base-field element cannot use fewer fixed-width digits.
-/
theorem width (b n : ℕ) (lo : 3 ≤ b) (hi : b ≤ 6)
    (encode : Fin p → Fin n → Fin (2^b)) (h : Function.Injective encode) :
    limbs b ≤ n := by
  have a := Fintype.card_le_of_injective encode h
  simp only [Fintype.card_fun, Fintype.card_fin] at a
  by_contra! small
  exact (not_le_of_gt (tight b lo hi).1)
    (a.trans (Nat.pow_le_pow_right (by positivity) (by omega)))

/--
id: F0443
from: [I0121, F0101, F0441]
keywords: [opening basis, digit width, quartic leaves]

Reflected quartic leaf counts and logical leaf slots for a full-width field element.
-/
theorem groups (b : ℕ) (lo : 3 ≤ b) (hi : b ≤ 6) :
    4*leaves b = 2^(b-1) ∧
      (limbs b,slots b) =
        if b=3 then (22,22) else if b=4 then (16,32) else if b=5 then (13,52) else (11,88) := by
  interval_cases b <;> decide

/--
id: F0444
from: [I0121, F0443]
keywords: [opening basis, digit width, word count]

Widening the digit reduces the number of words but increases logical quartic slots.
-/
theorem trade (a b : ℕ) (lo : 3 ≤ a) (hi : b ≤ 6) (lt : a < b) :
    limbs b < limbs a ∧ slots a < slots b := by
  have x : a ≤ 5 := by omega
  have y : 4 ≤ b := by omega
  interval_cases a <;> interval_cases b <;> first | omega | decide

-- A centered 64-bit field value need not itself have a 16-digit
-- signed hexadecimal representation. The representative can change.
def span : ℤ := (16^16-1)/15
def lower : ℤ := -8*span
def upper : ℤ := 7*span

/--
id: F0445
from: [I0121]
keywords: [opening basis, digit width, symmetric representative]

A canonical symmetric representative can exceed the positive balanced hexadecimal limit.
-/
theorem centered :
    upper < ((p:ℤ)-1)/2 ∧ upper-lower+1 = (p:ℤ)+59 := by decide

/--
id: F0446
from: [I0121, F0445]
keywords: [opening basis, digit width, modulus correction]

One modulus correction suffices for the asymmetric 16-digit interval.
-/
theorem representative (x : ℤ) (h : 0 ≤ x ∧ x < p) :
    let y := if x ≤ upper then x else x - p
    lower ≤ y ∧ y ≤ upper ∧ (y = x ∨ y = x - p) := by
  have lo : lower < 0 := by decide
  have hi : 0 ≤ upper := by decide
  have width := centered.2
  dsimp
  split <;> omega

/--
id: F0447
from: [I0121, F0446]
keywords: [opening basis, digit width, balanced hexadecimal]

Every integer in the consecutive balanced hexadecimal interval admits the requested expansion.
-/
theorem balanced (d : ℕ) (x : ℤ)
    (bounds : -8*((16:ℤ)^d-1)/15 ≤ x ∧ x ≤ 7*((16:ℤ)^d-1)/15)
    (div : 15 ∣ (16:ℤ)^d-1) :
    ∃ a : Fin d → ℤ, (∀ i, -8 ≤ a i ∧ a i ≤ 7) ∧
      x = ∑ i : Fin d, a i * 16^i.val := by
  induction d generalizing x with
  | zero =>
    refine ⟨Fin.elim0,fun i => Fin.elim0 i,?_⟩
    norm_num at bounds ⊢
    omega
  | succ d ih =>
    rw [pow_succ] at bounds div
    have h : 15 ∣ (16:ℤ)^d-1 := by omega
    let digit := (x+8)%16-8
    let y := (x+8)/16
    have split : x = digit + y*16 := by unfold digit y;omega
    obtain ⟨a,ha,hx⟩ := ih y (by unfold y;omega) h
    refine ⟨Fin.cons digit a, ?_,?_⟩
    · intro i
      cases i using Fin.cases with
      | zero => simp only [Fin.cons_zero]; unfold digit;omega
      | succ j => simpa using ha j
    rw [Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.val_zero, pow_zero, mul_one, Fin.cons_succ, Fin.val_succ,
      pow_succ, ← mul_assoc, ← Finset.sum_mul, ← hx]
    exact split

/--
id: F0448
from: [I0121, F0446, F0447]
keywords: [opening basis, digit width, field encoding]

Sixteen signed hexadecimal digits suffice modulo the base-field modulus.
-/
theorem fieldDigits (x : ℤ) (h : 0 ≤ x ∧ x < p) :
    ∃ a : Fin 16 → ℤ, (∀ i, -8 ≤ a i ∧ a i ≤ 7) ∧
    let y := ∑ i : Fin 16, a i * 16^i.val
    y = x ∨ y = x - p := by
  let y := if x ≤ upper then x else x - p
  have g : lower ≤ y ∧ y ≤ upper ∧ (y=x ∨ y=x-p) := representative x h
  have l : -8*((16:ℤ)^16-1)/15=lower := by decide
  have u : 7*((16:ℤ)^16-1)/15=upper := by decide
  obtain ⟨a,ha,ha'⟩ := balanced 16 y (by rw [l,u]; exact ⟨g.1,g.2.1⟩) (by decide)
  exact ⟨a,ha,by rw [← ha']; exact g.2.2⟩

/--
id: F0449
from: [I0121, F0356]
keywords: [opening basis, digit width, retained cost]

Under the fixed W outer profile this one term exceeds 33 percent of the original root.
-/
theorem retained (e t q : ℕ) :
    let fixed := 36*8*2048*1*22
    12976128 ≤ fixed + e + t + q ∧ 100*fixed > 33*39268352 := by
  dsimp
  omega

end Akita.OpeningBasis
