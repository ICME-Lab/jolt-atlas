import Akita.Fold

/-! What can be read from a single response on a restricted set?
The input domain must be established by the protocol or by prior computation. -/

namespace Akita.Restricted
open Function

variable {R X Y Z : Type*} [Ring R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y] [AddCommGroup Z] [Module R Z]

def differences (D : Set X) : Set X := {v | ∃ x ∈ D, ∃ y ∈ D, x - y = v}

/--
id: F0053
from: [I0052, F0001]
keywords: [restricted recovery, reachable differences, arbitrary decoder]

An arbitrary decoder only needs to agree on reachable differences.
Taking their linear span can strictly strengthen the condition.
-/
theorem read_iff (D : Set X) (S : X →ₗ[R] Y) (L : X →ₗ[R] Z) :
    FactorsThrough (fun x : D => L x) (fun x : D => S x) ↔
      ∀ v ∈ differences D, S v = 0 → L v = 0 := by
  constructor
  · rintro f _ ⟨x, hx, y, hy, rfl⟩ h
    rw [map_sub, sub_eq_zero] at h ⊢
    exact f (a := ⟨x, hx⟩) (b := ⟨y, hy⟩) h
  · intro f x y h
    exact sub_eq_zero.mp (by
      rw [← map_sub]
      exact f _ ⟨_, x.property, _, y.property, rfl⟩ (by rw [map_sub, sub_eq_zero]; exact h))

/--
id: F0054
from: [I0052, I0057, F0053]
keywords: [restricted recovery, reachable differences, injectivity]

Losslessness concerns the intersection with the actual difference set.
-/
theorem injective_iff (D : Set X) (S : X →ₗ[R] Y) :
    Set.InjOn S D ↔ ∀ v ∈ differences D, S v = 0 → v = 0 := by
  rw [← show (∀ v ∈ differences D, S v = 0 → (LinearMap.id : X →ₗ[R] X) v = 0) ↔
    ∀ v ∈ differences D, S v = 0 → v = 0 from Iff.rfl, ← read_iff]
  exact ⟨fun h x y he => h x.property y.property he,
    fun h x hx y hy he => h (a := ⟨x, hx⟩) (b := ⟨y, hy⟩) he⟩

/--
id: F0055
from: [I0054, I0057, F0005, F0051, F0052]
keywords: [restricted recovery, reachable differences, single block]

Known positions outside a single block need not be zero. A unit challenge
on that block suffices even when the common offset is nonzero.
-/
theorem one_block {B : Type*} [Fintype B] (c : B → R) (b : B) (unit : IsUnit (c b))
    (D : Set (B → X)) (fixed : ∀ x ∈ D, ∀ y ∈ D, ∀ i, i ≠ b → x i = y i) :
    Set.InjOn (Fold.response c) D := by
  intro x hx y hy h
  unfold Fold.response at h
  have hzero := sub_eq_zero.mpr h
  rw [← Finset.sum_sub_distrib, Fintype.sum_eq_single b] at hzero
  · funext i
    by_cases e : i = b
    · exact e.symm ▸ unit.smul_left_cancel.mp (sub_eq_zero.mp hzero)
    · exact fixed x hx y hy i e
  · intro j hj
    rw [fixed x hx y hy j hj, sub_self]

/--
id: F0056
from: [I0052, I0054, F0054]
keywords: [restricted recovery, reachable differences, two-block collision]

Even tiny coefficients do not in general suffice. After fixing a draw,
the swapped challenges give a collision when the domain permits them.
-/
theorem two_block_collision {A : Type*} [CommRing A] (c d : A) (hd : d ≠ 0)
    (D : Set A) (h0 : 0 ∈ D) (hc : c ∈ D) (hd' : d ∈ D) :
    ¬ Set.InjOn (fun x : A × A => c * x.1 + d * x.2) (D ×ˢ D) := by
  intro inj
  have eq := inj (x₁ := (d, 0)) (x₂ := (0, c)) ⟨hd', h0⟩ ⟨h0, hc⟩ (by simp [mul_comm])
  exact hd (congrArg Prod.fst eq)

end Akita.Restricted
