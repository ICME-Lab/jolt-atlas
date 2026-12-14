import Akita.Recovery
import Mathlib.LinearAlgebra.Prod

/-! A column split with an available sum. The maps act on entire row
tuples or on one row. The domain here is the unrestricted product. -/

namespace Akita.Tie
open Function LinearMap
variable {R X Y W Z : Type*} [Ring R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y] [AddCommGroup W] [Module R W]
  [AddCommGroup Z] [Module R Z]

/--
id: F0031
from: [I0047, F0001]
keywords: [linear recovery, split contributions, invisible directions]

The changes to a left contribution invisible in the total are
exactly the intersection of the left and right images.
-/
theorem invisible_split (A : X →ₗ[R] W) (B : Y →ₗ[R] W) :
    (ker (A.coprod B)).map (A.comp (fst R X Y)) = range A ⊓ range B := by
  ext w
  rw [Submodule.mem_map, Submodule.mem_inf]
  constructor
  · rintro ⟨⟨x,y⟩, h, rfl⟩
    have hz : A x + B y = 0 := mem_ker.mp h
    exact ⟨⟨x, rfl⟩, ⟨-y, (map_neg B y).trans (eq_neg_of_add_eq_zero_left hz).symm⟩⟩
  · rintro ⟨⟨x, rfl⟩, ⟨y, hy⟩⟩
    exact ⟨(x, -y), mem_ker.mpr (by simp [hy]), rfl⟩

/--
id: F0032
from: [I0047, F0001, F0031]
keywords: [linear recovery, split contributions, projected read]

A projected contribution can be reconstructed from the total
exactly when the projection kills every common image direction.
-/
theorem split_read_iff (A : X →ₗ[R] W) (B : Y →ₗ[R] W) (L : W →ₗ[R] Z) :
    FactorsThrough (L.comp (A.comp (fst R X Y))) (A.coprod B) ↔
      range A ⊓ range B ≤ ker L := by
  rw [recover_iff, ker_comp, ← Submodule.map_le_iff_le_comap, invisible_split]

/--
id: F0033
from: [I0047, F0003, F0031]
keywords: [linear recovery, split contributions, extra state capacity]

The smallest additional alphabet for a fixed projection is given
by the projected intersection. Use identity for all future reads.
-/
theorem split_extra_iff (A : X →ₗ[R] W) (B : Y →ₗ[R] W) (L : W →ₗ[R] Z) (T : Type*) :
    (∃ extra : X × Y → T, FactorsThrough (L.comp (A.comp (fst R X Y)))
      (fun x => (A.coprod B x, extra x))) ↔
      Nonempty (((range A ⊓ range B : Submodule R W).map L) ↪ T) := by
  rw [extra_state_iff, range_domRestrict, Submodule.map_comp, invisible_split]

end Akita.Tie
