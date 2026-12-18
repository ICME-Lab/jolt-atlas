import Akita.Fold59

/-! I0740. A final folded correction with a bounded high limb.
The accumulated products and optional endpoint are unsigned. -/
namespace Akita.Carry59
open RoundTie Fold59 ShortRebuild

/--
id: F5535
from: [I0740, F5507]
keywords: [twenty-bit carry, correction, unsigned words, shared cutoff]

A 20-bit carry leaves room in a 32-bit correction. The low two
limbs need no canonicality hypothesis.
-/
theorem carry (l h c : ℕ) (hl : l < 2^64) (hh : h < 2^64) (hc : c < 2^20) :
    body l h < 2^64 ∧ 59 ≤ charge l h c ∧ charge l h c < 2^32 ∧
    l + 2^64*h + 2^128*c + 59 =
       body l h + charge l h c + P*(h + high (col1 l h) + (2^64+59)*c) := by
  obtain ⟨_,_,hr,hd,hs,eq⟩ := columns l h 0 hl hh (by decide)
  unfold charge P at *
  omega

/--
id: F5536
from: [I0740, F5535]
keywords: [fold, biased reduction, wide sum, correction, unsigned carry]

The final overflow predicate covers any unsigned subtotal below
2^148 represented by the three limbs.
-/
theorem subtotal (n l h c : ℕ) (hn : n < 2^148) (hl : l < 2^64) (hh : h < 2^64)
    (hw : n = l + 2^64*h + 2^128*c) :
    finish (body l h) (charge l h c) = n%P := by
  obtain ⟨hr,hd,hs,eq⟩ := carry l h c hl hh (by omega)
  have e : n = (body l h + charge l h c - 59) +
      P*(h + high (col1 l h) + (2^64+59)*c) := by omega
  rw [e, Nat.add_mul_mod_self_left]
  generalize body l h = r at *
  generalize charge l h c = d at *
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
id: F5537
from: [I0740, F5536]
keywords: [affine fold, four products, unsigned accumulator, bounded dot product]

Up to 2^20 full-width products fit, even with one 64-bit
endpoint. The gap between a 128-bit word and a product of
two 64-bit words covers the endpoint at the maximal count.
-/
theorem products {ι : Type*} (s : Finset ι) (a b : ι → ℕ) (d l h c : ℕ)
    (hs : s.card ≤ 2^20) (ha : ∀ i ∈ s, a i < 2^64) (hb : ∀ i ∈ s, b i < 2^64)
    (hd : d < 2^64) (hl : l < 2^64) (hh : h < 2^64)
    (hw : d + ∑ i ∈ s, a i*b i = l + 2^64*h + 2^128*c) :
    finish (body l h) (charge l h c) = (d + ∑ i ∈ s, a i*b i)%P := by
  apply subtotal _ _ _ _ _ hl hh hw
  have bound : ∑ i ∈ s, a i*b i ≤ ∑ _i ∈ s, (2^64-1)*(2^64-1) := by
    apply Finset.sum_le_sum
    intro i hi
    have := ha i hi
    have := hb i hi
    exact Nat.mul_le_mul (by omega) (by omega)
  rw [Finset.sum_const, smul_eq_mul] at bound
  omega

end Akita.Carry59
