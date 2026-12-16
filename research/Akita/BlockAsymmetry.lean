import Akita.CommonTriangle
import Akita.PhysicalKeys

/-! I0366. The off-diagonal difference controls how many
linear totals suffice for a common bit on both operands. -/
namespace Akita.BlockAsymmetry
open Finset Module
noncomputable section
variable {F V W I : Type*} [Field F] [AddCommGroup V] [Module F V]
  [AddCommGroup W] [Module F W] [Fintype I]

def pair (x y : I → F) := ∑ i, x i * y i

/--
id: F2526
from: [I0366, F0690, F2521, E02671]
keywords: [mirrored time, causal attention, high diagonal, one total, reversed order]

In mirrored coordinates the strict opposite triangle and the
high-to-low rectangle have a common row total. The tail remains.
-/
theorem mirror (w X₀ X₁ Y₀ Y₁ Z : I → F) (low : I → I → Bool) (D : F) :
    (∑ i, ∑ j, if low i j then w i * X₀ i * Y₀ j else w i * X₁ i * Y₁ j) +
      pair w X₁ * (∑ j, Z j) + D =
    (∑ i, ∑ j, if low i j then w i * X₀ i * Y₀ j else 0) -
      (∑ i, ∑ j, if low i j then w i * X₁ i * Y₁ j else 0) +
      pair w X₁ * ((∑ j, Y₁ j) + ∑ j, Z j) + D := by
  rw [mul_add (pair w X₁),← add_assoc]
  simp only [pair,sum_mul]
  simp only [mul_sum]
  congr 2
  simp only [← sum_sub_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  cases low i j <;> simp

omit [AddCommGroup W] [Module F W] in
/--
id: F2527
from: [I0366, F1891, F1950, F2517, E02672, E02674]
keywords: [off-diagonal blocks, rank lower bound, linear observation, common point]

Let the difference C−B separate the left directions being
tested. If the residual is symmetric on the zero fiber, observing
one operand needs at least half that many scalars.
-/
theorem lower [Module.Finite F V] (C B : V → W → F)
    (obs : (V × V) →ₗ[F] (I → F))
    (sep : ∀ x, (∀ y, C x y = B x y) → x = 0)
    (same : ∀ x, obs (0,x) = 0 → obs (x,0) = 0 → ∀ y, C x y = B x y) :
    finrank F V ≤ 2 * Fintype.card I := by
  let f := (obs.comp (LinearMap.inr F V V)).prod (obs.comp (LinearMap.inl F V V))
  have inj : Function.Injective f := by
    apply (injective_iff_map_eq_zero _).mpr
    intro x h
    exact sep x (same x (congrArg Prod.fst h) (congrArg Prod.snd h))
  have h := LinearMap.finrank_le_finrank_of_injective inj
  rw [finrank_prod,finrank_pi] at h
  omega

/--
id: F2528
from: [I0366, F2527, E02672]
keywords: [off-diagonal difference, rank factorization, partial totals, asymmetric masks]

A pair of outer products needs only one observed total. At an
odd rank the last term can be paired with zero.
-/
theorem balance (C B : V → W → F)
    (u w : V →ₗ[F] (I → F)) (v z : W →ₗ[F] (I → F))
    (diff : ∀ x y, C x y - B x y = pair (u x) (v y) + pair (w x) (z y))
    (x : V) (y : W) :
    let h := fun a b => u b + w a
    let k := fun a b => v a - z b
    C x y - pair (h 0 x) (k y 0) = B x y - pair (h x 0) (k 0 y) := by
  dsimp
  simp only [map_zero,add_zero,zero_add,sub_zero,zero_sub]
  have s : pair (w x) (-z y) = -pair (w x) (z y) := by simp [pair,sum_neg_distrib]
  rw [s]
  linear_combination diff x y

def atBit (t : F) (M : V →ₗ[F] W →ₗ[F] F) (x : Bool → V) (y : Bool → W) :=
  M (CommonTriangle.blend t (x false) (x true)) (CommonTriangle.blend t (y false) (y true))

def form (t a b c d e : F) :=
  (1-t)^4*a+t*(1-t)^3*b+t^2*(1-t)^2*c+t^3*(1-t)*d+t^4*e

/--
id: F2529
from: [I0366, F2514, F2523, F2528, E02673]
keywords: [homogeneous substitution, degree four, common time, symmetric off-diagonal, Bernstein basis]

Bind the other four coordinates of the homogeneous quartic.
The middle coordinate is the entire symmetric residual.
-/
theorem shared (A B D : V →ₗ[F] W →ₗ[F] F) (x : Bool → V) (y : Bool → W) (t : F) :
    t^2*atBit t A x y + t*(1-t)*atBit t B x y + (1-t)^2*atBit t D x y =
    form t (D (x false) (y false))
      (D (x false) (y true) + D (x true) (y false) + B (x false) (y false))
      (A (x false) (y false) + B (x false) (y true) + B (x true) (y false) + D (x true) (y true))
      (A (x false) (y true) + A (x true) (y false) + B (x true) (y true))
      (A (x true) (y true)) := by
  simp [atBit,CommonTriangle.blend,form,smul_eq_mul]
  ring

/--
id: F2530
from: [I0366, F2529, E02673]
keywords: [degree four, interpolation, common time, affine terms]

A pending linear read can be included at the middle coordinate
with its two endpoint coefficients and the same time challenge.
-/
theorem linear (L R : V →ₗ[F] F) (x y : V) (t : F) :
    t^2*(1-t)*L (CommonTriangle.blend t x y) +
      t*(1-t)^2*R (CommonTriangle.blend t x y) =
    form t 0 (R x) (L x + R y) (L y) 0 := by
  simp [form,CommonTriangle.blend,smul_eq_mul]
  ring

end
end Akita.BlockAsymmetry
