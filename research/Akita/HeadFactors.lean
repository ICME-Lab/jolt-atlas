import Akita.BlockScores
import Akita.TerminalWeights
import Akita.SelectedKeys

/-! I0197. The two rounding planes use the same low time bits.
All score and fraction coefficients below remain independent. -/
namespace Akita.HeadFactors
open Finset Readback
variable {F I H : Type*} [CommRing F]

def live (row : I → Bool) (u : I → F) (i : I) : F := if row i then u i else 0

def diff (a b : F) := 2*(a-b)

/--
id: F1260
from: [I0197]
keywords: [slack planes, time mask, head factors]

Two rounding planes sharing a masked time vector give one common vector with two different head scalars.
-/
theorem planes (row : I → Bool) (u : I → F) (i : I) (a b : F) :
    ((if row i then 2*(a*u i)-2*(b*u i) else 0),
     (if row i then a*u i+b*u i else 0)) =
    (diff a b * live row u i, (a+b) * live row u i) := by
  unfold live diff
  split
  · apply Prod.ext <;> dsimp <;> ring
  · simp

/--
id: F1261
from: [I0197]
keywords: [virtual rounding, paired inequalities, denominator]

The bracketed coefficient of the numerator minus the normalized output uses the difference of the two weights. The denominator uses their sum.
-/
theorem slack (n z o a b : F) :
    a * (2*n+z-2*z*o) + b * (2*z-1-(2*n+z-2*z*o)) =
    diff a b * (n - z*o) + (a+b)*z - b := by
  unfold diff
  ring

/--
id: F1262
from: [I0197]
keywords: [weighted residue, padding, shift]

The additive shift multiplies its own row mask and is independent of the common time projection.
-/
theorem later (a b u v o μ pad : F) :
    2*(a*u-b*u)*(v-o)+(a*u+b*u)+μ*pad =
    diff a b * u * (v-o) + ((a+b)*u+μ*pad) := by
  unfold diff
  ring

/--
id: F1263
from: [I0197]
keywords: [padding, shift, counterexample]

Absorbing a shift on a padded row into the head weight on the masked real rows can lose it completely.
-/
theorem maskMatters :
    let u : ℤ := 0
    let μ : ℤ := 7
    (2+3)*u+μ*1 ≠ (2+3+μ)*u := by
  decide

/--
id: F1264
from: [I0197]
keywords: [separate points, rank one, counterexample]

A positive slack weight supported at one time and a negative slack contribution at a different time need not admit common time factors for their sum and difference.
-/
theorem unequalTime :
    ¬ ∃ (s r : ℤ) (u : Bool → ℤ),
      (∀ i, s*u i = if i then 2 else -2) ∧
      (∀ i, r*u i = 1) := by
  rintro ⟨s,r,u,hs,hr⟩
  have hn : r ≠ 0 := by
    intro h
    simpa [h] using hr true
  have h := mul_left_cancel₀ hn ((hr true).trans (hr false).symm)
  have a := hs true
  have b := hs false
  rw [h] at a
  norm_num at a b
  omega

variable {n : ℕ}

/--
id: F1265
from: [I0197, F0692]
keywords: [suffix scan, adjoint read, grouped-query attention]

The unpermuted value read uses a single inclusive and exclusive suffix scan before any head multiplier.
-/
theorem onePull (l h d b u : Fin n → F) (s : F) (j : Fin n) :
    (∑ i, (s*u i)*coeff l h d b i j) = s * pull l h d b u j := by
  rw [← suffixRead, mul_sum]
  simp only [mul_assoc]

/--
id: F1266
from: [I0197, F0691]
keywords: [row mass, channel projection, causal attention]

The output read uses the pointwise product of the row weights and the common causal row mass.
-/
theorem oneOutput (l h d b u : Fin n → F) (s : F) (i : Fin n) :
    (∑ j, (s*u i)*coeff l h d b i j) = s*(u i*mass l h d b i) := by
  rw [← mul_sum, rowMass, mul_assoc]

/--
id: F1267
from: [I0197, F0691]
keywords: [weighted residue, real rows, padding, shift]

Two row contractions cover both the original constants and the shifted constants.
-/
theorem constants (l h d b u p : Fin n → F) (r μ : F) :
    (∑ i, ∑ j, (r*u i+μ*p i)*coeff l h d b i j) =
    r*(∑ i, u i*mass l h d b i) + μ*(∑ i, p i*mass l h d b i) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_sum, rowMass, add_mul, mul_assoc, mul_assoc]

/--
id: F1268
from: [I0197, F1265, F1266, F1267]
keywords: [causal attention, fraction numerator, shared time weights]

The entire unpermuted numerator separates into a common value pull, an output weight and two scalar contractions.
-/
theorem fraction (l h d b u p v o : Fin n → F) (s r μ : F) :
    (∑ i, ∑ j, coeff l h d b i j * (s*u i*(v j - o i)+(r*u i + μ*p i))) =
      s * (∑ j, pull l h d b u j * v j) -
      s * (∑ i, u i * mass l h d b i * o i) +
      (r * (∑ i, u i * mass l h d b i) + μ * (∑ i, p i * mass l h d b i)) := by
  rw [← constants, mul_sum, mul_sum]
  conv_rhs =>
    lhs
    lhs
    arg 2
    ext j
    rw [← mul_assoc, ← onePull, sum_mul]
  conv_rhs =>
    lhs
    rhs
    arg 2
    ext i
    rw [← mul_assoc, ← oneOutput, sum_mul]
  rw [sum_comm (f := fun j i => s * u i * coeff l h d b i j * v j),
    ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  ring

/--
id: F1269
from: [I0197]
keywords: [omitted winner, maximum gather, diagonal swap]

The missing winner adds three unshifted terms with shared high-row weights. The key index may repeat.
-/
theorem restore (m : Finset I) (u v o : I → F) (p : I → I) (peak s r : F) :
    (∑ i ∈ m, peak * (s*u i*(v (p i)-o i)+r*u i)) =
    peak*s * (∑ i ∈ m, u i * v (p i)) -
      peak*s * (∑ i ∈ m, u i * o i) + peak*r * (∑ i ∈ m, u i) := by
  simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F1270
from: [I0197, F1265]
keywords: [grouped-query attention, value projection, shared keys]

Two queries sharing a value vector can combine their distinct gains after one common pull.
-/
theorem paired (l h d b u v : Fin n → F) (a c s t : F) :
    (∑ i, ∑ j, coeff l h d b i j * (a * (s*u i) * v j + c * (t*u i) * v j)) =
      (a*s + c*t) * (∑ j, pull l h d b u j * v j) := by
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← mul_assoc, ← onePull, sum_mul]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F1271
from: [I0197]
keywords: [terminal evaluation, rank one, head mix]

A single time contraction serves every head when the two head equalities and the gain stay on the head axis.
-/
theorem projection (heads : Finset H) (positions : Finset I)
    (x y gain : H → F) (w a : I → F) :
    (∑ h ∈ heads, (x h * y h) * (∑ i ∈ positions, w i * (gain h * a i))) =
      (∑ h ∈ heads, x h * y h * gain h) * (∑ i ∈ positions, w i * a i) := by
  rw [sum_mul]
  refine sum_congr rfl fun h _ => ?_
  rw [mul_sum, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F1272
from: [I0197, F1271]
keywords: [selected key, terminal evaluation, score gap, fraction numerator]

The four row-terminal coefficients split over the two axes. The score and fraction factors are independent and the last one carries a minus sign.
-/
theorem terminal (heads : Finset H) (positions : Finset I)
    (x y gain s g : H → F) (w time mass score high u f : I → F) (peak beta : F) :
    (∑ h ∈ heads, (x h * y h) *
      ∑ i ∈ positions, w i *
       (gain h * time i * mass i + gain h * time i * score i +
         peak * (s h * u i) * high i - beta * g h * f i * (s h * u i))) =
    (∑ h ∈ heads, x h * y h * gain h) *
        (∑ i ∈ positions, w i * (time i * mass i + time i * score i)) +
    (∑ h ∈ heads, x h * y h * (peak * s h)) * (∑ i ∈ positions, w i * (u i * high i)) -
    (∑ h ∈ heads, x h * y h * (beta * g h * s h)) * (∑ i ∈ positions, w i * (f i * u i)) := by
  rw [← projection, ← projection, ← projection, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun h _ => ?_
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F1273
from: [I0197]
keywords: [operation count, verifier, row scan]

The enumeration of a fixed number of shared time terms removes one set of rows per extra head per layer, before scalar overhead.
-/
theorem work (layers heads rows terms : ℕ) (h : 1 ≤ heads) :
    layers * heads * rows * terms - layers * rows * terms =
      layers * (heads - 1) * rows * terms := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [Nat.add_sub_cancel_left]
  rw [show layers * (1 + k) * rows * terms =
    layers * rows * terms + layers * k * rows * terms by ring]
  omega

/--
id: F1274
from: [I0197]
keywords: [Qwen3-0.6B, verifier, row projection]

For 28 layers, 16 heads and 1,024 positions, the four shared time terms remove 1,720,320 term visits and one shared scan removes 430,080 row visits.
-/
theorem dimensions :
    28*16*1024*4 - 28*1024*4 = 1720320 ∧
    28*16*1024 - 28*1024 = 430080 := by
  decide

end Akita.HeadFactors
