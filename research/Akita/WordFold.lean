import Akita.Tiled

/-! Exact aggregation before the first two mixed sumcheck rounds.
Only the range test is invariant under reflection. All signed reads
and their quadratic penalties survive in a separate small matrix. -/

namespace Akita.WordFold
open Finset

variable {A : Type*} [Field A]
variable {I J K : Type*} [Fintype I] [Fintype J] [Fintype K]

def mix (t a b : A) := a+(b-a)*t

/--
id: F0202
from: [I0088, F0180]
keywords: [digit Fold, range polynomial, quadratic reconstruction]

The remaining ordered sum is determined by its two endpoint
values and a single product of differences.
-/
theorem quadratic (t x y a b : A) :
    mix t x y * mix t a b =
      mix t (x*a) (y*b) + t*(t-1)*(y-x)*(b-a) := by
  unfold mix
  ring

/--
id: F0203
from: [I0068, I0088]
keywords: [digit Fold, range polynomial, reflection symmetry]

Reflecting an entire word, including every signed cell, commutes
with any affine fold. A single-cell sign change need not commute.
-/
theorem reflect (t x y : A) :
    mix t (-x-1) (-y-1) = -mix t x y - 1 := by
  unfold mix
  ring

/--
id: F0204
from: [I0088, F0166, F0203]
keywords: [digit Fold, range polynomial, reflected range]

A range calculation may forget which of the two reflected words
occurred. This is valid at non-Boolean challenge points too.
-/
theorem reflect_test (x : A) :
    Octal.test (-x-1) = Octal.test x := by
  have h : (-x-1)*(-x-1+1) = x*(x+1) := by ring
  simp only [Octal.test,h]

/--
id: F0205
from: [I0088, F0204]
keywords: [digit Fold, range polynomial, signed read counterexample]

The quotient by reflection does not suffice for a signed read.
Folding the two range images before evaluating the image also fails.
-/
theorem premature_image :
    let image := fun z : ℚ => z*(z+1)
    image 0 = image (-1) ∧ (0:ℚ) ≠ -1 ∧
      image (mix 2 0 (-1)) ≠ mix 2 (image 0) (image (-1)) := by
  norm_num [mix]

/--
id: F0206
from: [I0088, F0069, F0204]
keywords: [digit Fold, range polynomial, histogram aggregation]

A whole class may use either reflected representative without
any assumption on injectivity of the challenge-dependent fold.
-/
theorem histogram [DecidableEq K] (key : I → K) (w x : I → A) (rep : K → A)
    (members : ∀ i, x i = rep (key i) ∨ x i = -rep (key i)-1) :
    (∑ i, w i * Octal.test (x i)) =
    ∑ k, (∑ i with key i = k, w i) * Octal.test (rep k) := by
  have h := Sparse.grouped key w (fun k => Octal.test (rep k))
  simp only [Fold.response,Function.comp_apply,smul_eq_mul] at h
  refine Eq.trans (sum_congr rfl fun i _ => ?_) h
  rcases members i with e|e
  · rw [e]
  · rw [e,reflect_test]

/--
id: F0207
from: [I0088, F0206]
keywords: [digit Fold, range polynomial, pair marginals]

First-round pair weights are marginals of the four-cell weights.
The high bit of the two-bit prefix uses the original selector, not a
challenge that has yet to be drawn.
-/
theorem marginal (t : A) (w g : K → A) (lhs rhs : K → K) :
    (∑ k, w k * mix t (g (lhs k)) (g (rhs k))) =
    (1-t)*(∑ k, w k * g (lhs k)) + t*(∑ k, w k * g (rhs k)) := by
  rw [mul_sum,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun k _ => ?_
  unfold mix
  ring

def matrix (d l : I → J → A) (q : I → A) (a b : J) : A :=
  ∑ i, d i a * (l i b + q i * d i b)

/--
id: F0208
from: [I0088, F0180]
keywords: [digit Fold, range polynomial, signed matrix]

For every fold vector, the same signed matrix supplies the entire
linear read and the penalty term. q may vary between words.
-/
theorem signed (d l : I → J → A) (q : I → A) (v : J → A) :
    (∑ i, (∑ a, v a * d i a) * ∑ b, v b * (l i b + q i * d i b)) =
    ∑ a, ∑ b, v a * v b * matrix d l q a b := by
  simp only [matrix,mul_sum,sum_mul]
  rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun a _ => sum_congr rfl fun i _ => ?_
  ring

omit [Fintype J] in
/--
id: F0209
from: [I0088, F0208]
keywords: [digit Fold, range polynomial, sparse winner]

Rank-one column reads, offsets and sparse winner reads leave
four short sums and a weighted Gram matrix when J has four elements.
-/
theorem decompose (d extra : I → J → A) (u z q : I → A) (a : J → A) (j k : J) :
    matrix d (fun i b => u i * a b + z i + extra i b) q j k =
    (∑ i, d i j * u i) * a k + (∑ i, d i j * z i) +
      (∑ i, d i j * extra i k) + ∑ i, q i * (d i j * d i k) := by
  unfold matrix
  rw [sum_mul,← sum_add_distrib,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F0210
from: [I0088, F0206, F0207, F0208]
keywords: [digit Fold, range polynomial, evaluation count]

Through degree nine, count evaluations of the eight-root polynomial
alone. This excludes histogram building and all other protocol costs.
-/
theorem counts :
    9*((2:ℕ)^24-1) = 150994935 ∧
    9*(8^2/2+8^4/2+2^22-1:ℕ) = 37767447 ∧
    (8:ℕ)^8/2 > 2^21 := by decide

end Akita.WordFold
