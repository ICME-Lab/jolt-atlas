import Akita.WeightBasis
import Akita.TileStars

/-! I0584. Change registered column length after a common matrix projection. -/
namespace Akita.ModelExtentGrid
open Finset WordFold WeightBasis DeferredUpdates
noncomputable section
variable {F : Type} [Field F] {B G T I J : Type}

/--
id: F3904
from: [I0575, I0584, F3852, E04097]
keywords: [packed tile, quadratic round, public correction, shorter column, delay]

The high corrections travel with their matrices in the tile sumcheck.
A shorter group can wait through that draw.
-/
theorem slot (a b u v h k x z d : F) :
    nextClaim (a*(u+h) + b*(v+k) + z*d) (a*(u+h))
      ((b-a)*(v+k-(u+h))) x =
    mix x a b * (mix x u v + mix x h k) + (x*z)*d := by
  rw [pair]
  unfold mix
  ring

/--
id: F3905
from: [I0119, I0578, I0584, E04097]
keywords: [point correction, cross term, omitted correction, Boolean product, counterexample]

A correction supported away from the selector can have a nonzero
cross term even though the original weighted correction was zero.
-/
theorem lost (x : F) (a : x≠0) (b : x≠1) :
    (1:F)*0+0*1=0 ∧ mix x 1 0 * mix x 0 1 ≠ 0 := by
  refine ⟨by ring,?_⟩
  apply mul_ne_zero
  · convert sub_ne_zero.mpr b.symm using 1
    unfold mix
    ring
  · simpa [mix] using a

/--
id: F3906
from: [I0086, I0111, I0578, I0584, E04097]
keywords: [split rows, shorter polynomial, chopped row axis, shared evaluation]

The high row directions recombine the returned shorter columns
and the additive correction at exactly the original coordinates.
-/
theorem pieces [Fintype B] [Fintype I] [Fintype J] (h : B → F) (r : I → F) (q : J → F)
    (m c : B → I → J → F) :
    (∑ b, ∑ i, ∑ j, h b*r i*q j*(m b i j+c b i j)) =
    ∑ b, h b*((∑ i, ∑ j, r i*q j*m b i j)+(∑ i, ∑ j, r i*q j*c b i j)) := by
  simp only [mul_add,mul_sum,sum_add_distrib,mul_assoc]

/--
id: F3907
from: [I0111, I0119, I0581, I0584, F0431, E04097]
keywords: [affine trace, packed column, slot selector, projected coefficient, unresolved query]

After receiving every packed model value, distribute the whole
corrected value over the affine selector to obtain one linear trace read.
-/
theorem terminal [Fintype G] [Fintype B] [Fintype T] (s : B → F) (y : G → F)
    (c a : G → B → F) (p : G → B → T → F) (x : T → F) :
    let w := fun g => y g + ∑ b, s b * c g b
    (∑ g, w g * ∑ b, s b * (a g b + ∑ t, p g b t * x t)) =
      (∑ g, w g * ∑ b, s b * a g b) +
        ∑ t, (∑ g, w g * ∑ b, s b*p g b t) * x t := by
  intro w
  let u := fun g t => ∑ b, s b*p g b t
  have e (g : G) :
      (∑ b, s b * (a g b + ∑ t, p g b t * x t)) =
        (∑ b, s b * a g b) + expand univ u x g := by
    simp only [expand,u,LowProjection.project,mul_add,sum_add_distrib,mul_sum,sum_mul]
    congr 1
    rw [sum_comm]
    exact sum_congr rfl fun t _ => sum_congr rfl fun b _ => by ring
  simp only [e]
  simp only [mul_add,sum_add_distrib]
  rw [transpose univ univ u w x]
  simp only [shrink, LowProjection.project, u, mul_comm]

/--
id: F3908
from: [I0583, I0584, E04097, E04102]
keywords: [input scale, model column, multilinear projection, physical query, diagonal]

A public scale that already reached the channel point stays in its
own slot selector before the new projection on the tile axis.
-/
theorem shift [Fintype B] [Fintype J] (s : B → F) (q : J → F)
    (a : B → F) (d x : B → J → F) :
    (∑ b, s b*(a b*(∑ j, q j*d b j)*(∑ j, q j*x b j))) =
      ∑ j, q j * ∑ b, s b * a b * (∑ k, q k*d b k) * x b j := by
  have e (h : B → F) :
      (∑ b, s b*(a b*h b*(∑ j, q j*x b j))) =
        ∑ j, q j * ∑ b, s b * a b * h b * x b j := by
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun b _ => by ring
  exact e (fun b => ∑ j, q j*d b j)
end
end Akita.ModelExtentGrid
