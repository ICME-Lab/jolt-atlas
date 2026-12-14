import Akita.Residency

/-! Fixed masks of eight rows. The row coefficients in this result
can be fresh on every request even though the masks are static. -/

namespace Akita.FixedKeys
open Finset
variable {A I J B : Type*} [CommRing A] [Fintype I] [Fintype J] [Fintype B]

/--
id: F0247
from: [I0097, F0069]
keywords: [fixed weights, subset sums, signed powers of two]

A table of subset sums, followed by the signed powers of two,
evaluates the same dot product for every row challenge.
-/
theorem subsets (a : B → I → A) (bit : B → I → J → Bool)
    (base : J → A) :
    (∑ b, ∑ i, a b i * ∑ j, if bit b i j then base j else 0) =
    ∑ j, base j * ∑ b, ∑ i with bit b i j, a b i := by
  simp only [mul_sum,sum_filter]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  cases h : bit b i j <;> simp [mul_comm]

/--
id: F0248
from: [I0053, I0097, F0247]
keywords: [fixed weights, subset sums, sparse correction]

Only nonzero correction positions have to be read.
-/
theorem correction [DecidableEq A] (a x h : I → A) :
    (∑ i, a i * (x i + 256*h i)) =
    (∑ i, a i * x i) + 256 * ∑ i with h i ≠ 0, a i * h i := by
  rw [sum_filter,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  by_cases z : h i = 0
  · simp [z]
  simp only [z,ne_eq,not_false_eq_true,if_true]
  ring

/--
id: F0249
from: [I0053, I0097, F0248]
keywords: [fixed weights, subset sums, balanced byte]

The high correction is small for every permitted registered
integer. No assumption on the measured exceptional frequency is used.
-/
theorem balanced (w : ℤ) (lo : -2048 ≤ w) (hi : w < 2048) :
    let h := (w+128)/256
    let d := w-256*h
    (-128:ℤ) ≤ d ∧ d < 128 ∧ -8 ≤ h ∧ h ≤ 8 ∧ w = d+256*h := by
  dsimp
  omega

/--
id: F0250
from: [I0097, F0247, F0249]
keywords: [fixed weights, subset sums, bit decomposition]

A shared signed byte can be recovered by eight doublings and
additions including the high correction, with a negative sign bit.
-/
theorem digits (a b c d e f g h t : A) :
    a+2*(b+2*(c+2*(d+2*(e+2*(f+2*(g+2*(-h+2*t))))))) =
    a+2*b+4*c+8*d+16*e+32*f+64*g-128*h+256*t := by ring

/--
id: F0251
from: [I0097, F0247]
keywords: [fixed weights, subset sums, projection size]

The table only depends on the 1,024 row scalars. With a new
projection it costs at most one addition per nonempty mask.
-/
theorem sizes :
    128*(256-1:ℕ) = 32640 ∧ 128*256*16 = (524288:ℕ) ∧
    595984384 + 4*586288 = (598329536:ℕ) ∧
    2*38*2^24 = (1275068416:ℕ) := by decide

end Akita.FixedKeys
