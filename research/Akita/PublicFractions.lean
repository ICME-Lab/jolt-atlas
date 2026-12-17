import Akita.RationalRuns
import Akita.Reciprocals

/-! I0631. Reduce many public rational columns at a shared low point.
All claims and true labels in the projection are fixed before its tags. -/
namespace Akita.PublicFractions
open Finset
noncomputable section
variable {F I J : Type*} [Field F]

/--
id: F4294
from: [I0631, F0945, E04495]
keywords: [public rational column, mixed poles, late tags, conditional soundness]

An incorrect component can survive the combined equation with genuine
labels and genuine tree result on at most one field fraction of tag vectors.
The claim does not price a dishonest continuation of the tree.
-/
theorem project [Fintype F] [Fintype I] [DecidableEq I]
    (claim label probe : I → F) (η : F) (i : I)
    (wrong : claim i ≠ label i + η*probe i)
    (s : Finset (I → F))
    (pass : ∀ t ∈ s, (∑ b, t b*claim b) - (∑ b, t b*label b) =
        η*(∑ b, t b*probe b)) :
    Suffix.bound (Suffix.Q F) 1 s := by
  let d := fun b => claim b - (label b + η*probe b)
  apply Reciprocals.affine 0 d i (sub_ne_zero.mpr wrong)
  intro t ht
  change 0 + ∑ b, t b * (claim b - (label b + η*probe b)) = 0
  simp only [zero_add,mul_sub,mul_add,sum_sub_distrib,sum_add_distrib]
  have eq : ∑ b, t b*(η*probe b) = η*∑ b, t b*probe b := by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [eq]
  linear_combination pass t ht

/--
id: F4295
from: [I0631, E04495]
keywords: [fraction tree, public weight, shifted key, truncated domain]

The block-weighted scalar has exactly the old two-pole numerator and
denominator with one additional factor on its occurrence weight.
-/
theorem regroup (blocks : Finset I) (live : I → Finset J) (x : I → J → F)
    (t : I → F) (w : J → F) (a b c : F) :
    (∑ i ∈ blocks, t i * ∑ j ∈ live i,
        w j * ((c-x i j)/((a-x i j)*(b-x i j)))) =
    ∑ i ∈ blocks, ∑ j ∈ live i,
        ((c-x i j)*(t i*w j))/((a-x i j)*(b-x i j)) := by
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4296
from: [I0631]
keywords: [padding, live pole, denominator product, zero weight]

Padding with the zero key preserves nonvanishing when zero already
occurs. This test is independent of the projection coefficients.
-/
theorem pad (s u : Finset I) [DecidableEq I] (x : I → F) (a b : F)
    (sub : s ⊆ u) (zero : ∃ i ∈ s, x i=0) :
    let y := fun i => if i ∈ s then x i else 0
    (∏ i ∈ u, (a-y i)*(b-y i)) ≠ 0 ↔ ∀ i ∈ s, a ≠ x i ∧ b ≠ x i := by
  dsimp only
  rw [prod_ne_zero_iff]
  simp only [mul_ne_zero_iff, sub_ne_zero]
  constructor
  · intro h i hi
    simpa [hi] using h i (sub hi)
  · intro h i _
    by_cases hi : i ∈ s
    · simpa [hi] using h i hi
    · obtain ⟨k,hk,hz⟩ := zero
      simpa [hi,hz] using h k hk

/--
id: F4297
from: [I0631, F4191]
keywords: [weighted index, key terminal, affine interval, prefix sum]

Two prefix sums suffice to evaluate an affine stretch of public keys.
The offset includes the fixed imaginary marker on a mass address.
-/
theorem progression (w : ℕ → F) (x : F) (a b : ℕ) (hab : a ≤ b) :
    (∑ i ∈ Ico a b, w i * (x+i)) =
      ((∑ i ∈ range b, w i) - ∑ i ∈ range a, w i)*x +
      ((∑ i ∈ range b, w i * i) - ∑ i ∈ range a, w i * i) := by
  simp only [mul_add,sum_add_distrib]
  rw [RationalRuns.run w x a b hab, sum_Ico_eq_sub _ hab]

/--
id: F4298
from: [I0631]
keywords: [partial block, equality vector, product terminal, public weight]

Only the initial live segment of each block contributes to the final
weight read, including zero length and a one-element last block.
-/
theorem masked (blocks : Finset I) (n : I → ℕ) (u t : I → F) (v w : ℕ → F) :
    (∑ i ∈ blocks, ∑ j ∈ range (n i), (u i*v j)*(t i*w j)) =
    ∑ i ∈ blocks, u i*t i * ∑ j ∈ range (n i), v j*w j := by
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4299
from: [I0630, I0631]
keywords: [gate plateau, aligned dyadic interval, rounding constant]

If the divisor and half-divisor shift are aligned to the block,
the positive tail label is constant on that entire block.
-/
theorem constant (x d w a q i : ℤ) (hd : 0 < d) (hw : 0 < w)
    (base : x+d/2=d*q+w*a) (room : w*a<d) (bound : d=w*(d/w))
    (ha : 0 ≤ a) (hi : 0 ≤ i ∧ i<w) : (x+i+d/2)/d=q := by
  have le : w*(a+1) ≤ d := by
    have h : a < d/w := lt_of_mul_lt_mul_left (by rw [← bound]; exact room) hw.le
    exact (mul_le_mul_of_nonneg_left (by omega : a+1 ≤ d/w) hw.le).trans_eq bound.symm
  have z : 0 ≤ w*a+i := add_nonneg (mul_nonneg hw.le ha) hi.1
  have u : w*a+i < d := by linarith only [hi.2,le]
  rw [show x+i+d/2=w*a+i+d*q by linarith,Int.add_mul_ediv_left _ _ hd.ne',
      Int.ediv_eq_zero_of_lt z u,zero_add]

/--
id: F4300
from: [I0630, I0631]
keywords: [positive plateau, shifted label, shared remainder, block offset]

For a wider block the aligned start is removed before computing
the common rounded label of each possible low displacement.
-/
theorem translated (d q i : ℤ) (hd : 0 < d) :
    (d*q+i+d/2)/d=q+(i+d/2)/d := by
  rw [show d*q+i+d/2=i+d/2+d*q by ring,Int.add_mul_ediv_left _ _ hd.ne',add_comm]

/--
id: F4301
from: [I0630, I0631]
keywords: [equality weights, low bits, shared label sum, key translation]

Once the equality vector has factored, every complete block with
the same low displacement function uses the same weighted residual.
-/
theorem repeated (s : Finset I) (v : Finset J) (u base : I → F) (w f : J → F) :
    (∑ i ∈ s, ∑ j ∈ v, u i*w j*(base i+f j)) =
      (∑ i ∈ s, u i*base i)*(∑ j ∈ v, w j) +
      (∑ i ∈ s, u i)*(∑ j ∈ v, w j*f j) := by
  rw [sum_mul,sum_mul,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4302
from: [I0631, E04502]
keywords: [GKR message count, transcript, table depth, extension element]

Count the two roots, all cubic messages, four fields per fraction
level, and the final product endpoints. The 25 tags share one draw.
-/
theorem dimensions :
    let d : ℕ := 23
    2+3*(d*(d+1)/2)+4*d+2 = 924 ∧ 924*16=14784 ∧
    1+2*d+d*(d+1)/2+1 = 324 ∧
    25+2*d+d*(d+1)/2+1 = 348 ∧
    1+(3*d*(d+1)/2+2*d+1)=876 ∧ 25*2^18 ≤ 2^d := by decide

end
end Akita.PublicFractions
