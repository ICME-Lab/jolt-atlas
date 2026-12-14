import Akita.Sparse
import Akita.Octal
import Akita.Tagged

/-! Shared equations for the projection and causal-attention experiments.
All sums are algebraic. Only the last division uses integer rounding. -/

namespace Akita.Tiled
open Finset

variable {I J T S G H : Type*} [Fintype I] [Fintype J] [Fintype T] [Fintype S]
  {A : Type*} [CommRing A]

/--
id: F0180
from: [I0080, I0086, F0069]
keywords: [tiled projection, inference, shared row challenge]

A shared output row and position challenge leaves one dot product
per tile. Tiles in the same output group receive the same tag.
-/
theorem project (chunk : T → G) (tag : G → A) (a : I → A) (b : S → A)
    (w : T → I → J → A) (x : T → S → J → A) :
    (∑ t, tag (chunk t) * ∑ i, a i * ∑ s, b s * ∑ j, w t i j * x t s j) =
    ∑ t, ∑ j, (∑ i, a i * w t i j) * (tag (chunk t) * ∑ s, b s * x t s j) := by
  refine sum_congr rfl fun t _ => ?_
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun s _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  ring

/--
id: F0181
from: [I0086, F0180]
keywords: [tiled projection, inference, tied embedding, vocabulary head]

For a tied matrix, fold both the dense head and the sparse
embedding read along the same input index.
-/
theorem tied (w : I → J → A) (a c : I → A) (x h : J → A) :
    (∑ i, a i * ∑ j, w i j * x j) + (∑ i, c i * ∑ j, w i j * h j) =
    ∑ j, ((∑ i, a i * w i j) * x j + (∑ i, c i * w i j) * h j) := by
  rw [sum_add_distrib]
  simp only [mul_sum,sum_mul,← mul_assoc]
  congr 1 <;> rw [sum_comm]

/--
id: F0182
from: [I0079, I0080, F0069, F0161]
keywords: [tiled projection, inference, affine offset, V]

Include the affine offset when reading V through its upper digits.
The grouped query heads can use different weights.
-/
theorem upper [DecidableEq J] (key : I → J) (c : I → A)
    (offset : A) (d : J → T → A) (v : T → A) :
    (∑ i, c i * (offset + ∑ t, v t * d (key i) t)) =
    offset * (∑ i, c i) +
      ∑ j, ∑ t, ((∑ i with key i = j, c i) * v t) * d j t := by
  have q := Sparse.grouped key c (fun j => ∑ t, v t * d j t)
  simp only [Fold.response,Function.comp_apply,smul_eq_mul] at q
  simp only [mul_add,sum_add_distrib]
  rw [q,← sum_mul,mul_comm _ offset]
  simp only [mul_sum,← mul_assoc]

/--
id: F0183
from: [I0080, I0082, F0069]
keywords: [tiled projection, inference, attention aggregation]

Aggregation must precede integer division. This equality works
with arbitrary weights and includes the denominator.
-/
theorem attention [DecidableEq J] (key : I → J) (c : I → ℤ) (v : J → ℤ) :
    let mass := fun j => ∑ i with key i = j, c i
    let den := ∑ i, c i
    (∑ j, mass j) = den ∧
      (2 * (∑ i, c i * v (key i)) + den) / (2 * den) =
      (2 * (∑ j, mass j * v j) + (∑ j, mass j)) / (2 * (∑ j, mass j)) := by
  have h := Sparse.grouped key c v
  have g := Sparse.grouped key c (fun _ => (1:ℤ))
  simp only [Fold.response,Function.comp_apply,smul_eq_mul,mul_one] at h g
  dsimp
  exact ⟨g.symm, by rw [← g,h]⟩

/--
id: F0184
from: [I0080, F0180]
keywords: [tiled projection, inference, premature rounding]

Rounding a split input at the tile boundary changes its result.
-/
theorem premature :
    ((511+512)/1024 : ℤ) + (511+512)/1024 ≠ (511+511+512)/1024 := by decide

/--
id: F0185
from: [I0081, F0179]
keywords: [tiled projection, inference, arity bound]

The maximum layout has 24 variables. This also bounds the
one-, 98- and 402-ID controls under the same per-message distance.
-/
theorem arithmetic_bound (n : ℕ) (hn : n ≤ 24) :
    ((n:ℚ)+1+n*9) / (18446744073709551557^2) + ((n:ℚ)+4)/2^161 < 1/2^120 := by
  have h : (n:ℚ) ≤ 24 := by exact_mod_cast hn
  linarith

end Akita.Tiled
