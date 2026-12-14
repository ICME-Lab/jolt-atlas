import Akita.LowProjection

/-! Repeated input vectors give an exact sparse factorization of the
coefficient side of the *column* rounds. Tile challenges come later. -/
namespace Akita.WeightBasis
open Finset LowProjection

variable {I J K : Type*} {F : Type*} [Field F]

def expand (b : Finset J) (u : I → J → F) (v : J → F) (i : I) : F :=
  project b (u i) v

def shrink (s : Finset I) (u : I → J → F) (w : I → F) (j : J) : F :=
  project s (fun i => u i j) w

/--
id: F0431
from: [I0119, F0180, F0407]
keywords: [weight projection, shared selector, transpose]

Projecting the weights by the transpose of the input selector gives the same scalar.
-/
theorem transpose (s : Finset I) (b : Finset J) (u : I → J → F)
    (w : I → F) (v : J → F) :
    ∑ i ∈ s, w i * expand b u v i =
      ∑ j ∈ b, shrink s u w j * v j := by
  simp only [expand, shrink, project, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

/--
id: F0432
from: [I0119, F0431, F0406]
keywords: [weight projection, shared selector, column challenge]

The same sparse selector commutes with every column challenge on both sides.
-/
theorem column (s : Finset I) (b : Finset J) (u : I → J → F)
    (w z : I → F) (v h : J → F) (r : F) :
    ∑ i ∈ s, mix r (w i) (z i) * mix r (expand b u v i) (expand b u h i) =
      ∑ j ∈ b, mix r (shrink s u w j) (shrink s u z j) * mix r (v j) (h j) := by
  simp only [expand,shrink,← commute]
  exact transpose s b u (fun i => mix r (w i) (z i)) (fun j => mix r (v j) (h j))

/--
id: F0433
from: [I0119, F0410]
keywords: [weight projection, shared selector, bilinear samples]

Three aggregate scalars recover any number of samples of a bilinear message.
-/
theorem three (s : Finset I) (w z v h : I → F) (r : F) :
    ∑ i ∈ s, mix r (w i) (z i) * mix r (v i) (h i) =
    mix r (∑ i ∈ s, w i * v i) (∑ i ∈ s, z i * h i) +
      (∑ i ∈ s, (z i-w i)*(h i-v i)) * r * (r-1) := by
  simp_rw [samples]
  simp only [mix,sum_add_distrib,← sum_mul,sum_sub_distrib]
  ring

/--
id: F0434
from: [I0119, F0432]
keywords: [weight projection, shared selector, linear contraction]

Any shared linear column contraction can precede or follow both tile contractions.
-/
theorem arbitraryPrefix (s : Finset I) (b : Finset J) (cols : Finset K)
    (u : I → J → F) (w : K → I → F) (v : K → J → F) (ch : K → F) :
    (∀ i, ∑ k ∈ cols, ch k * expand b u (v k) i =
      expand b u (fun j => ∑ k ∈ cols, ch k * v k j) i) ∧
    (∀ j, ∑ k ∈ cols, ch k * shrink s u (w k) j =
      shrink s u (fun i => ∑ k ∈ cols, ch k * w k i) j) := by
  constructor <;> intro a <;> simp only [expand,shrink,project,mul_sum] <;> rw [sum_comm] <;>
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0435
from: [I0119, F0431]
keywords: [weight projection, shared selector, repeated embedding]

Repeated embedding reads at a tile contribute the sum of their coefficients.
-/
theorem repeated {A : Type*} (ids : Finset A) (t : A → I) (weight : A → F)
    (w : I → F) [DecidableEq I] (s : Finset I) (mem : ∀ i ∈ ids, t i ∈ s) :
    ∑ i ∈ ids, weight i * w (t i) =
      ∑ k ∈ s, (∑ i ∈ ids, if t i = k then weight i else 0) * w k := by
  simp only [sum_mul]
  rw [sum_comm (s:=s)]
  refine sum_congr rfl fun i hi => ?_
  rw [sum_eq_single_of_mem (t i) (mem i hi)]
  · simp
  · intro k _ ne
    simp [Ne.symm ne]

/--
id: F0436
from: [I0119, F0431, F0229]
keywords: [weight projection, shared selector, late tile selector]

An extra late tile selector acts on the original weights even after the first contraction.
-/
theorem transfer (s : Finset I) (b : Finset J) (u : I → J → F)
    (w a : I → F) (v : J → F) :
    ∑ i ∈ s, w i * (expand b u v i + a i) =
      ∑ j ∈ b, shrink s u w j * v j + ∑ i ∈ s, w i * a i := by
  simp only [mul_add,sum_add_distrib,transpose]

/--
id: F0437
from: [I0119, F0431]
keywords: [weight projection, shared selector, recoverable reads]

Equal projected weights agree on every input represented by the selector.
-/
theorem recoverable (s : Finset I) (b : Finset J) (u : I → J → F)
    (v : J → F) (w z : I → F)
    (same : ∀ j ∈ b, shrink s u w j = shrink s u z j) :
    ∑ i ∈ s, w i * expand b u v i = ∑ i ∈ s, z i * expand b u v i := by
  rw [transpose,transpose]
  exact sum_congr rfl fun j hj => by rw [same j hj]

/--
id: F0438
from: [I0119, F0436, F0437]
keywords: [weight projection, shared selector, missing tile]

A tile absent from every initial selector cannot be recovered from projected weights.
-/
theorem blindTile (s : Finset I) (u : I → J → F) (down : I)
    [DecidableEq I] (mem : down ∈ s) (blind : ∀ j, u down j = 0) :
    ∃ w z : I → F, (∀ j, shrink s u w j = shrink s u z j) ∧ w down ≠ z down := by
  refine ⟨fun i => if i = down then 1 else 0, fun _ => 0, ?_, by simp⟩
  intro j
  simp only [shrink,project,mul_zero,sum_const_zero]
  rw [sum_eq_single_of_mem down mem]
  · simp [blind]
  · intro i _ ne
    simp [ne]

/--
id: F0439
from: [I0119, F0437]
keywords: [weight projection, shared selector, affine fold counterexample]

An unweighted sum need not determine a later affine fold along the tile axis.
-/
theorem afterTileMix :
    ∃ x y a b : ℚ, x+y = a+b ∧ mix 2 x y ≠ mix 2 a b := by
  exact ⟨1,0,0,1,by norm_num [mix]⟩

def projectedCost (edges : ℕ) := edges*1024 + (3+2)*114*1023 + edges
def denseCost (edges : ℕ) := edges*1024 + (3+1)*608*1023

/--
id: F0440
from: [I0119, F0433, F0435]
keywords: [weight projection, shared selector, payload cost]

Count the projected roles, payload reduction and charged field products for ten 1024-column rounds.
-/
theorem geometry (ids distinct : ℕ) (hi : ids ≤ 27) (hd : distinct ≤ ids) :
    28*(1+2+1)+2 = 114 ∧ 28*(4+2+6)+149+distinct ≤ 512 ∧
    608*1024*16 - 2*114*1024*16 = 6225920 ∧
    3 * projectedCost (485+distinct) < 2 * denseCost (485+ids) ∧
    projectedCost (485+distinct) ≤ 1107910 := by
  unfold projectedCost denseCost
  omega

end Akita.WeightBasis
