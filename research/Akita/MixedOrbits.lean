import Akita.SelectorEnergy
import Akita.RotatedMasks
import Akita.SingleRoot
import Mathlib.Algebra.BigOperators.Fin

/-! I0300. Put some output rows and some input positions on
the same orbit. Account separately for the two sides of the draw. -/
namespace Akita.MixedOrbits
open Finset SelectorEnergy
noncomputable section

section M
variable {F R A B G J : Type*} [Field F] [CommRing R] [Algebra F R]
    [Fintype A] [Fintype B] [Fintype G] [Fintype J]

def pack (e : A → B → R) (w : A → B → F) : R :=
  ∑ i, ∑ j, algebraMap F R (w i j) * e i j

/--
id: F2104
from: [I0300, I0103]
keywords: [mixed orbit, common contraction, ring-valued partial]

Packing the output and surviving input coordinates before contraction
leaves exactly the same ring-valued partial.
-/
theorem partials (e : A → B → R) (w : J → A → B → F) (x : J → F) :
    pack e (fun i j => ∑ k, x k * w k i j) =
    ∑ k, algebraMap F R (x k) * pack e (w k) := by
  simp only [pack,map_sum,map_mul,mul_sum,sum_mul,mul_assoc]
  rw [sum_comm (s := (univ : Finset J))]
  exact sum_congr rfl fun _ _ => sum_comm

/--
id: F2105
from: [I0300, F2104]
keywords: [moving the projection, sparse selector, mixed orbit]

The post-draw equality can be checked without rereading W if the
selected table is already authenticated and the column factors agree.
-/
theorem project (e : A → B → R) (w : G → J → A → B → F) (x : J → F) (s : G → R) :
    Fold.response s (fun g => pack e (fun i j => ∑ k, x k * w g k i j)) =
    ∑ k, algebraMap F R (x k) * Fold.response s (fun g => pack e (w g k)) := by
  simp only [partials,Fold.response,smul_eq_mul,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_left_comm ..

/--
id: F2106
from: [I0300, F1562]
keywords: [matrix product, mixed orbit, application projection, common inputs]

The ordinary projected value on a matrix factors through the
same mixed partials when the input mask separates.
-/
theorem scalar (w : G → J → A → B → F) (r : G → A → F) (x : J → F) (y : B → F) :
    (∑ g, ∑ i, r g i * ∑ k, ∑ j, w g k i j * (x k * y j)) =
    ∑ g, ∑ i, ∑ j, (r g i * y j) * ∑ k, x k * w g k i j := by
  refine sum_congr rfl fun g _ => sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  simp only [mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F2107
from: [I0300, I0253, F1563]
keywords: [first matrix contraction, transposed product, shared roles, stored rows]

One column vector suffices for every recipient when all piece
weights factor into common tags and a recipient-specific scalar.
-/
theorem first (w : J → A → B → F) (row : A → F) (tag : J → F)
    (y : B → F) (s : F) :
    (∑ j, (s * tag j) * ∑ b, (∑ a, row a * w j a b) * y b) =
    s * ∑ b, (∑ j, tag j * ∑ a, row a * w j a b) * y b := by
  simp only [mul_sum,sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end M

/--
id: F2108
from: [I0300, I0298]
keywords: [partial size, projected size, mixed orbit, retained words]

The two logical lengths have fixed product at a fixed orbit size
and digit count, before padding and additional commitments.
-/
theorem area (g a h b t d : ℕ) :
    (16*(g*a)*b)*(2*t*d*a*(h*b)) = 32*t*d*(a*b)*((g*a)*(h*b)) := by ring

/--
id: F2109
from: [I0300, F2108]
keywords: [grouping, combined storage, lower envelope]

The sum of the two sizes satisfies an exact identity exposing the
loss for unequal sizes. This sum need not be a simultaneous peak.
-/
theorem balance (g a h b t d : ℕ) :
    let l := 16*(g*a)*b
    let r := 2*t*d*a*(h*b)
    (l+r)^2 = 128*t*d*(a*b)*((g*a)*(h*b)) + (l-r:ℤ)^2 := by
  dsimp
  have e := congrArg (fun v : ℕ => (v : ℤ)) (area g a h b t d)
  push_cast at e
  linear_combination 4*e

/--
id: F2110
from: [I0300, F2108]
keywords: [discrete optimum, mixed orbit, row packing]

Doubling rows per orbit and halving the surviving input count is
favorable precisely at the indicated ratio for fixed d and t.
-/
theorem move (x y : ℕ) : x + 2*y ≤ 2*x + y ↔ y ≤ x := by omega

/--
id: F2111
from: [I0300, F2096, F2097, E02429]
keywords: [integer ball, challenge repetition, concatenation]

Concatenation preserves every ordered pair of selector indices at
twice the dimension and twice the squared energy.
-/
theorem concatenate (s a k : ℕ) :
    (ball s a k).card ^ 2 ≤ (ball (s+s) a (k+k)).card := by
  have cost_two (x y : Fin s → Digit a) :
      mass (Fin.append x y) = mass x + mass y := by
    simp only [mass,Fin.sum_univ_add,Fin.append_left,Fin.append_right]
  let f : ↥(ball s a k) × ↥(ball s a k) → ↥(ball (s+s) a (k+k)) :=
    fun p => ⟨Fin.append p.1.val p.2.val, mem_filter.mpr ⟨mem_univ _, by
      rw [cost_two]
      exact Nat.add_le_add (mem_filter.mp p.1.property).2 (mem_filter.mp p.2.property).2⟩⟩
  have inj : Function.Injective f := by
    rintro ⟨⟨x,hx⟩,⟨y,hy⟩⟩ ⟨⟨u,hu⟩,⟨v,hv⟩⟩ e
    have h : Fin.append x y = Fin.append u v := congrArg Subtype.val e
    apply Prod.ext <;> apply Subtype.ext <;> funext i
    · simpa [Fin.append_left] using congrFun h (Fin.castAdd s i)
    · simpa only [Fin.append_right] using congrFun h (Fin.natAdd s i)
  simpa only [sq,Fintype.card_prod,Fintype.card_coe] using
    Fintype.card_le_of_injective f inj

/--
id: F2112
from: [I0300, F2097, F2102, F2111, E02429]
keywords: [parallel tests, projected rows, energy, selector capacity]

Trading two independent tests for one double orbit preserves
capacity, number of represented output rows and the uniform
per-coefficient budget when the mixed block count halves.
-/
theorem coalesce (g a b k H d t L : ℕ) (size : L ≤ (ball (a*b) H k).card ^ (2*t)) :
    L ≤ (ball ((2*a)*b) H (k+k)).card ^ t ∧
    g*(k+k)*d^2 = (2*g)*k*d^2 ∧ t*(2*a) = (2*t)*a ∧ g*(2*a) = (2*g)*a := by
  rw [pow_mul] at size
  refine ⟨size.trans ?_,by ring,by ring,by ring⟩
  rw [show 2*a*b = a*b + a*b by ring]
  exact Nat.pow_le_pow_left (concatenate ..) _

end
end Akita.MixedOrbits
