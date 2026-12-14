import Akita.Paired
import Akita.Tie

/-! Each coordinate below is a whole element of the challenge ring S.
Rows moved by the S action share the same column weights and digit layout.
The formulas apply to source values after recomposing Akita's own digits. -/

namespace Akita.Tie
variable {S J U : Type*} [CommRing S] [Fintype J]

def matrixSide (θ : U → J → S) : (J → S) →ₗ[S] (U → S) where
  toFun v u := ∑ j, θ u j * v j
  map_add' x y := by ext u; simp [mul_add, Finset.sum_add_distrib]
  map_smul' a x := by ext u; simp [Finset.mul_sum, mul_left_comm]

def digitSide (U : Type*) (low radix : S) :
    (U → Fin 3 → S × S) →ₗ[S] (U → S) where
  toFun z u := ∑ l, radix ^ l.val * ((z u l).1 + low * (z u l).2)
  map_add' x y := by
    ext u
    simp only [Pi.add_apply, Prod.fst_add, Prod.snd_add, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  map_smul' a x := by
    ext u
    simp only [Pi.smul_apply, Prod.smul_fst, Prod.smul_snd, RingHom.id_apply,
      smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring

/--
id: F0024
from: [I0042, I0043, F0017, F0019]
keywords: [packed rows, digit decomposition, zero padding]

On full blocks, and on tails padded by the digit representation of zero,
subtracting the public offset in each lane is exactly the packed TIE relation.
The mask records the offset in ring coordinates, not as a constant polynomial.
-/
theorem digit_equation (θ : U → J → S) (low radix : S) (mask : Fin 3 → S)
    (x : J → S) (z : U → Fin 3 → S × S) :
    digitSide U low radix z - matrixSide θ x = (fun _ => ∑ l, radix ^ l.val * mask l) ↔
    ∀ u, ∑ l, radix ^ l.val * ((z u l).1 + low * (z u l).2 - mask l) =
      ∑ j, θ u j * x j := by
  rw [funext_iff]
  apply forall_congr'
  intro u
  change (∑ l, radix ^ l.val * ((z u l).1 + low * (z u l).2)) - (∑ j, θ u j * x j) = _ ↔ _
  simp only [mul_sub, Finset.sum_sub_distrib]
  rw [sub_eq_iff_eq_add, sub_eq_iff_eq_add, add_comm]

/--
id: F0025
from: [I0043, F0024]
keywords: [packed rows, digit decomposition, Theta contraction]

The Theta contraction can be moved onto public row weights. This is
algebraic equality of folded checks, not an optimization of initial commits.
-/
theorem projected_check [Fintype U] (θ : U → J → S) (weights : U → S)
    (x : J → S) (g k : U → S) :
    (∑ u, weights u * (g u - matrixSide θ x u - k u)) =
      (∑ u, weights u * g u) - (∑ j, (∑ u, weights u * θ u j) * x j) - ∑ u, weights u * k u := by
  simp only [matrixSide, LinearMap.coe_mk, AddHom.coe_mk, mul_sub,
    Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm (f := fun u j => weights u * (θ u j * x j))]

end Akita.Tie
