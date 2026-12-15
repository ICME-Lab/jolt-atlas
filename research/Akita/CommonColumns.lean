import Akita.ShiftRank
import Akita.CarryMask
import Akita.WeightBasis

/-! I0310. Shared right coefficient vectors, a single radix point and
the cost of the underlying image basis. -/
namespace Akita.CommonColumns
open Finset Module
noncomputable section
variable {F I J K : Type*} [Field F]

/--
id: F2180
from: [I0310, I0119, F0431, F0434, E02474]
keywords: [common right factor, matrix projection, coefficient comparison, linear read]

Computing the products against fixed right vectors and then mixing
their rows works on all matrices exactly for the stated factorization.
-/
theorem exactRows [Fintype I] [Fintype J] [Fintype K]
    (x : I → J → F) (a : I → K → F) (u : K → J → F) :
    (∀ w : I → J → F, (∑ i, ∑ j, w i j * x i j) =
      ∑ i, ∑ k, a i k * ∑ j, w i j * u k j) ↔
      ∀ i j, x i j = ∑ k, a i k * u k j := by
  classical
  have changeOrder (w : I → J → F) :
      (∑ i, ∑ k, a i k * ∑ j, w i j * u k j) =
      ∑ i, ∑ j, w i j * ∑ k, a i k * u k j := by
    refine sum_congr rfl fun i _ => ?_
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring
  simp_rw [changeOrder]
  constructor
  · intro ok i j
    have h := ok (fun r s => if i=r then if j=s then 1 else 0 else 0)
    simpa [ite_mul] using h
  · intro ok w
    simp_rw [ok]

abbrev rowSpace (x : I → J → F) := Submodule.span F (Set.range x)

/--
id: F2181
from: [I0310, F2180, E02474]
keywords: [number of projections, stacked rows, span, matrix rank]

Take the row index to include the query number. A common collection
of right factors needs at least the rank of all the stacked rows.
-/
theorem lower [Fintype K] [Fintype J] (x : I → J → F) (a : I → K → F) (u : K → J → F)
    (ok : ∀ i j, x i j = ∑ k, a i k * u k j) :
    finrank F (rowSpace x) ≤ Fintype.card K := by
  let U := rowSpace u
  have sub : rowSpace x ≤ U := by
    apply Submodule.span_le.mpr
    rintro _ ⟨i,rfl⟩
    have eq : x i = ∑ k, a i k • u k := by
      funext j
      simpa only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul] using ok i j
    rw [eq]
    exact U.sum_mem fun k _ => U.smul_mem _ (Submodule.subset_span ⟨k,rfl⟩)
  exact (Submodule.finrank_mono sub).trans (finrank_range_le_card u)

/--
id: F2182
from: [I0310, F2181]
keywords: [projection basis, minimal factorization, shared right vectors]

With known coefficients the rank is attainable. This is an
algebraic count and does not bound the cost of finding the basis.
-/
theorem attain [Fintype J] (x : I → J → F) :
    ∃ a : I → Fin (finrank F (rowSpace x)) → F,
      ∃ u : Fin (finrank F (rowSpace x)) → J → F,
        ∀ i j, x i j = ∑ k, a i k * u k j := by
  let R := rowSpace x
  let b := finBasis F R
  let y := fun i => (⟨x i,Submodule.subset_span ⟨i,rfl⟩⟩ : R)
  refine ⟨fun i k => b.repr (y i) k, fun k => (b k).val, fun i j => ?_⟩
  have h := congrArg (fun z : R => R.subtype z) (b.sum_repr (y i))
  simp only [map_sum, map_smul] at h
  simpa only [sum_apply, Pi.smul_apply, smul_eq_mul] using congrFun h.symm j

def weight [Fintype K] (r : K → F) (u : K → Bool) : F :=
  ∏ k, if u k then r k else 1-r k

/--
id: F2183
from: [I0310, F2181, E02474]
keywords: [equality polynomial, Boolean interpolation, common point]

Every feature index has a point at which just its coefficient is one.
-/
theorem boolean [Fintype K] (j i : K → Bool) [Decidable (i = j)] :
    weight (fun k => if j k then (1:F) else 0) i = if i=j then 1 else 0 := by
  split
  · rename_i e
    subst i
    exact prod_eq_one fun k _ => by cases h : j k <;> simp [h]
  · rename_i ne
    obtain ⟨k,h⟩ := Function.ne_iff.mp ne
    apply prod_eq_zero (mem_univ k)
    cases hi : i k <;> cases hj : j k <;> simp_all

/--
id: F2184
from: [I0310, F2181, F2183]
keywords: [universal basis, preprocessing, equality mask, all columns]

A single linear basis fixed before every possible feature point
must already span the entire feature space.
-/
theorem fixed [Fintype K] [DecidableEq K] [Fintype J] (u : J → (K → Bool) → F)
    (a : (K → F) → J → F)
    (ok : ∀ r i, weight r i = ∑ j, a r j * u j i) :
    Fintype.card (K → Bool) ≤ Fintype.card J := by
  classical
  let x := fun r : K → F => weight r
  have full : rowSpace x = ⊤ := by
    apply top_unique
    intro v _
    let p := fun (j : K → Bool) k => if j k then (1:F) else 0
    have eq : v = ∑ j, v j • x (p j) := by
      funext i
      simp only [sum_apply,Pi.smul_apply,smul_eq_mul,x,p,boolean,mul_ite,mul_one,mul_zero]
      simp
    rw [eq]
    exact Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _
      (Submodule.subset_span ⟨p j,rfl⟩)
  have h := lower x a u ok
  rw [full,finrank_top,finrank_pi] at h
  exact h

/--
id: F2185
from: [I0310, I0306, F2131, F2155, E02472]
keywords: [image reuse, common multiplier, linear map, block registration]

The same input action on several portions of a block lets those
portions share one precomputed image per input feature.
-/
theorem fuse {R X Y : Type*} [CommRing R] [AddCommGroup X] [Module R X]
    [AddCommGroup Y] [Module R Y] [Fintype I] [Fintype J]
    (A : X →ₗ[R] Y) (v : I → J → X) (u : J → R) :
    (∑ j, u j • A (∑ i, v i j)) = A (∑ i, ∑ j, u j • v i j) := by
  simp only [map_sum, map_smul, smul_sum]
  rw [sum_comm]

/--
id: F2186
from: [I0310, F2185]
keywords: [independent points, image ambiguity, missing layer factor]

Independent actions need not descend to a fused image.
-/
theorem separate :
    ∃ a b c d x y : ℤ, a+b=c+d ∧ x*a+y*b ≠ x*c+y*d :=
  ⟨1,0,0,1,2,3,by decide⟩

/--
id: F2187
from: [I0310, I0304, F2136, F2156, E02472]
keywords: [geometric weights, equality polynomial, radix decoding, normalization]

The radix weights are a single multilinear equality mask times a
scalar. The exponent of each bit can be chosen separately.
-/
theorem radix [Fintype K] (b : F) (step : K → ℕ)
    (live : ∀ i, 1+b^(step i) ≠ 0) (u : K → Bool) :
    (∏ i, (1+b^(step i))) * weight (fun i => b^(step i)/(1+b^(step i))) u =
      b^(∑ i, if u i then step i else 0) := by
  unfold weight
  rw [← prod_mul_distrib, ← Finset.prod_pow_eq_pow_sum]
  refine prod_congr rfl fun i _ => ?_
  have h := live i
  cases e : u i <;> simp only [Bool.false_eq_true, if_false, if_true, pow_zero] <;>
    field_simp
  ring

/--
id: F2188
from: [I0310, F2187]
keywords: [multilinear evaluation, digit recomposition, common row point]

The radix coordinates can be appended to an arbitrary linear
read on the other axes of the output.
-/
theorem point [Fintype K] [DecidableEq K] [Fintype I] (b : F) (step : K → ℕ)
    (live : ∀ i, 1+b^(step i) ≠ 0) (a : I → F) (z : I → (K → Bool) → F) :
    (∏ i, (1+b^(step i))) *
      (∑ i, ∑ u, a i * weight (fun j => b^(step j)/(1+b^(step j))) u * z i u) =
    ∑ i, a i * (∑ u, b^(∑ j, if u j then step j else 0) * z i u) := by
  simp only [mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun u _ => ?_
  rw [← radix b step live u]
  ring

/--
id: F2189
from: [I0310, F2187]
keywords: [degenerate point, normalization obstruction, signed weight]

An opposite pair cannot be a scaled ordinary one-bit evaluation.
-/
theorem bad (s r : ℚ) : ¬(s*(1-r)=1 ∧ s*r=(-1)) := by
  rintro ⟨a,b⟩
  have : s=0 := by linarith
  simp [this] at b

/--
id: F2190
from: [I0310, I0309, F2143, E02471]
keywords: [image crossover, positions per block, ring rows, padded output]

Even an ideal dense registration cannot beat a signed i16 matrix
if the number of positions is too small for the output copies.
-/
theorem obstruction (D P n R m k h blocks : ℕ)
    (pos : 0 < P) (cover : n*R*k ≤ D*P*blocks) (small : P ≤ 4*h*R*k) :
    2*n*m ≤ 8*D*h*m*blocks := by
  apply Nat.le_of_mul_le_mul_right _ pos
  calc
    _ ≤ 2*n*m*(4*h*R*k) := Nat.mul_le_mul_left _ small
    _ = (8*h*m)*(n*R*k) := by ring
    _ ≤ (8*h*m)*(D*P*blocks) := Nat.mul_le_mul_left _ cover
    _ = _ := by ring

/--
id: F2191
from: [I0310, F2190, E02471, E02472]
keywords: [dense image, signed product, break-even, joint storage, padding]

For two signed components include the exact unused capacity in the
dense image table. This charges the logical product before padding it.
-/
theorem threshold (D P n R m h blocks used : ℕ) (pos : 0 < P)
    (fill : D*P*blocks = n*R+used) :
    4*n*R + 8*D*h*m*blocks < 2*n*m ↔
      n*(2*R*P+4*h*R*m) + 4*h*m*used < n*m*P := by
  have eq : (4*n*R + 8*D*h*m*blocks)*P =
      (n*(2*R*P+4*h*R*m)+4*h*m*used)*2 := by
    calc
      _ = 4*n*R*P + 8*h*m*(D*P*blocks) := by ring
      _ = _ := by rw [fill]; ring
  rw [← Nat.mul_lt_mul_right pos, eq, show 2*n*m*P=n*m*P*2 by ring,
      Nat.mul_lt_mul_right (show 0 < 2 by omega)]

end
end Akita.CommonColumns
