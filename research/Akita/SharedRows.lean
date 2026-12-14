import Akita.Residency

/-! In a causal pass the token IDs are fixed before either projection.
Prove the row selection first. Its challenges supply the row point
used by the dense read. Retain partial sums only on touched tiles. -/

namespace Akita.SharedRows
open Finset WordFold
variable {A I J B T : Type*} [Field A] [Fintype I] [Fintype J] [Fintype B] [Fintype T]

omit [Fintype J] in
/--
id: F0252
from: [I0099, F0180]
keywords: [shared rows, weight opening, dense tile decomposition]

Low and high bits of a dense read of a tile can be separated
without assuming any relation between their challenges.
-/
theorem split (w : B → I → J → A) (a : I → A) (b : B → A) (j : J) :
    (∑ u, ∑ i, (b u * a i) * w u i j) = ∑ u, b u * ∑ i, a i * w u i j := by
  simp only [mul_sum,mul_assoc]

/--
id: F0253
from: [I0099, F0181, F0252]
keywords: [shared rows, weight opening, retained partials]

Dotting just the retained partials with the input selector is
enough for the remaining row rounds.
-/
theorem middle (w : I → J → A) (a : I → A) (h : J → A) :
    (∑ i, a i * ∑ j, w i j * h j) = ∑ j, (∑ i, a i * w i j) * h j := by
  simp only [mul_sum,sum_mul,mul_assoc]
  rw [sum_comm]

/--
id: F0254
from: [I0099, F0069]
keywords: [shared rows, weight opening, embedding selector]

A block outside the support of the fixed ID selector contributes
zero even at non-Boolean sample points of its low coordinates.
-/
theorem inactive (s w : I → A) (a : I → A) (z : ∀ i, s i = 0) :
    (∑ i, a i * s i) * (∑ i, a i * w i) = 0 := by simp [z]

/--
id: F0255
from: [I0099, F0254]
keywords: [shared rows, weight opening, cross-block mixing]

The high part can only be skipped before it mixes with active
blocks. A zero selector at one endpoint is insufficient.
-/
theorem cross_block :
    (0:ℚ)*1 = 0 ∧ mix 2 (1:ℚ) 0 * mix 2 0 1 ≠ 0 := by norm_num [mix]

/--
id: F0256
from: [I0099, F0181, F0253]
keywords: [shared rows, weight opening, merged claims]

Merge the terminal row claim at its actual point into the dense
read with an independent tag, keeping the same column variables.
-/
theorem merge (w x : T → J → A) (s : T → A) (h : J → A) (tag : A) :
    (∑ t, ∑ j, w t j * x t j) + tag * (∑ t, s t * ∑ j, w t j * h j) =
    ∑ t, ∑ j, w t j * (x t j + tag * s t * h j) := by
  simp only [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0257
from: [I0099, F0173, F0256]
keywords: [shared rows, weight opening, tag isolation]

Conditional on earlier draws and messages, at most one value of
the final tag can cancel a nonzero embedding residual.
-/
theorem unique_tag (g h x y : A) (bad : g ≠ 0)
    (p : h+x*g = 0) (q : h+y*g = 0) : x = y := by
  exact mul_right_cancel₀ bad (add_left_cancel (p.trans q.symm))

/--
id: F0258
from: [I0099, F0175, F0176, F0232, F0257]
keywords: [shared rows, weight opening, interactive soundness]

The estimate is conditional on the interactive error bounds.
A false input and a true input with a different false constraint are
separate cases. Summing the two would lose the numerical margin.
-/
theorem budget (inputBad : Bool) (first suffix loss : ℚ)
    (early : first ≤ (if inputBad then 11 + 10 * 2 + 1 else 25 + 1))
    (tail : suffix ≤ 24*9+1+6)
    (risk : loss ≤ (first+suffix)/(18446744073709551557^2) + 42/2^161) :
    loss < 1/2^120 := by
  have top : first ≤ 32 := by cases inputBad <;> norm_num at early <;> linarith
  have k : (first+suffix)/(18446744073709551557^2) ≤ (255:ℚ)/(18446744073709551557^2) := by
    exact div_le_div_of_nonneg_right (by linarith) (by positivity)
  have m : (255:ℚ)/(18446744073709551557^2) + 42/2^161 < 1/2^120 := by norm_num
  linarith

/--
id: F0259
from: [I0098, I0099, F0252, F0253]
keywords: [shared rows, weight opening, extra work]

The extra work is a selection of row blocks, a dot product on
partial rows, and finishing the original projection from those partials.
A is the number of touched tiles and D the number of distinct blocks.
-/
theorem extras :
    let k := (1024:ℕ)
    let b := (128:ℕ)
    let work := fun a d => d*b*k+2*a*(k/b)*k
    work 12 14 = 2031616 ∧ work 4 8 = 1114112 ∧
    16*12*(k/b)*k = 1572864 ∧ 16*4*(k/b)*k = 524288 ∧
    work 12 14 < 8*16*k*k ∧ work 4 8 < 3*16*k*k := by decide

end Akita.SharedRows
