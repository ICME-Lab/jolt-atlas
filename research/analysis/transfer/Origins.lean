import Akita.PaddedWords
import Akita.QuotientCorrection

/-! Check old interval constants via the general criterion and contrast
a case in which the high word alone is determined. -/
open Akita PaddedWords

private abbrev L : ℤ := -10157667644275083161
private abbrev U : ℤ := 6228066523695970725
private abbrev D : ℤ := 2^32
private abbrev b : ℤ := 2^31
private abbrev valid (j m : ℤ) :=
  ((start D b j ≤ L ∧ U ≤ finish D b j m) ∧
    raw RoundTie.P L U (start D b j) (finish D b j m))

example (j : ℤ) : valid j (2^32) ↔ -2844882558 ≤ j ∧ j ≤ -2365016296 := by
  exact origin L U D b j _ (by decide) (by decide) (by decide)

example : valid (-(2^31)-2^28) (2^32) := by
  exact (origin _ _ _ _ _ _ (by decide) (by decide) (by decide)).mpr (by decide)

example (j : ℤ) : ¬ valid j (2^31) := by
  intro h
  have t : -697398910 ≤ j ∧ j ≤ -2365016296 :=
    (origin L U D b j (2^31) (by decide) (by decide) (by decide)).mp h
  omega

example : high 307 4947 5253 512 256 10 1 ∧
    ¬ raw 307 4947 5253 (start 512 256 10) (finish 512 256 10 1) := by
  refine ⟨(high_iff _ _ _ _ _ _ (by decide) (by decide) (by decide)
    (by decide)).mpr (Or.inl rfl),fun f => ?_⟩
  have bad := f 4998 5305 (by decide) (by decide) (by decide)
  exact (by decide : (4998:ℤ) ≠ 5305) bad
