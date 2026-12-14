import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Isomorphisms
import Mathlib.Data.Fintype.Card

/-! Exact recovery by a prover. All available information, including any inputs
for recomputation, belongs in the state. No efficiency or binding is implied. -/

namespace Akita
open Function LinearMap

variable {R V W U A : Type*} [Ring R] [AddCommGroup V] [AddCommGroup W] [AddCommGroup U]
  [Module R V] [Module R W] [Module R U]

/--
id: F0001
from: [I0012]
keywords: [linear recovery, summary kernel, vanishing read]

A read is determined by a linear summary precisely when it vanishes on lost directions.
This criterion allows arbitrary decoders, even over a ring.
-/
theorem recover_iff (S : V →ₗ[R] W) (L : V →ₗ[R] U) :
    FactorsThrough L S ↔ ker S ≤ ker L := by
  constructor
  · intro h x hx
    exact mem_ker.mpr ((h ((mem_ker.mp hx).trans (map_zero S).symm)).trans (map_zero L))
  · intro h x y hxy
    apply sub_eq_zero.mp
    rw [← map_sub]
    exact mem_ker.mp (h (mem_ker.mpr (by rw [map_sub, hxy, sub_self])))

/--
id: F0002
from: [I0012, F0001]
keywords: [linear recovery, summary kernel, linear decoder]

Over a field one can take the decoder linear on the entire state space,
including states that the encoder never attains.
-/
theorem linear_recovery_iff {K : Type*} [Field K] [Module K V] [Module K W] [Module K U]
    (S : V →ₗ[K] W) (L : V →ₗ[K] U) :
    (∃ T : W →ₗ[K] U, T.comp S = L) ↔ ker S ≤ ker L := by
  constructor
  · rintro ⟨T, rfl⟩
    exact ker_le_ker_comp S T
  · intro h
    let f := ((ker S).liftQ L h).comp S.quotKerEquivRange.symm.toLinearMap
    obtain ⟨T, hT⟩ := f.exists_extend
    refine ⟨T, LinearMap.ext fun x => ?_⟩
    have ht := LinearMap.ext_iff.mp hT (S.rangeRestrict x)
    change T (S x) = (ker S).liftQ L h (S.quotKerEquivRange.symm ⟨S x, _⟩) at ht
    rw [quotKerEquivRange_symm_apply_image] at ht
    exact ht

/--
id: F0003
from: [I0012, I0031, F0001]
keywords: [linear recovery, summary kernel, extra state capacity]

Exact capacity of additional state for a linear read. Its alphabet must
accommodate the image of the missing directions, and that is sufficient.
Neither the encoder of the extra state nor the decoder has to be linear.
-/
theorem extra_state_iff (S : V →ₗ[R] W) (L : V →ₗ[R] U) (A : Type*) :
    (∃ extra : V → A, FactorsThrough L (fun x => (S x, extra x))) ↔
      Nonempty (range (L.domRestrict (ker S)) ↪ A) := by
  let M := L.domRestrict (ker S)
  constructor
  · rintro ⟨extra, h⟩
    have hpre : ∀ y : range M, ∃ v : ker S, L v.val = y.val := fun y => y.property
    choose pre hp using hpre
    refine ⟨⟨fun y => extra (pre y), ?_⟩⟩
    intro x y he
    apply Subtype.ext
    rw [← hp x, ← hp y]
    exact h (Prod.ext ((mem_ker.mp (pre x).property).trans
      (mem_ker.mp (pre y).property).symm) he)
  · rintro ⟨enc⟩
    let base (x : V) := invFun S (S x)
    have diff (x : V) : x - base x ∈ ker S := by
      rw [mem_ker, map_sub, sub_eq_zero]
      exact (invFun_eq (f := S) ⟨x, rfl⟩).symm
    let delta (x : V) : range M := ⟨L (x - base x), ⟨⟨_, diff x⟩, rfl⟩⟩
    refine ⟨fun x => enc (delta x), ?_⟩
    intro x y h
    have hb : base x = base y := congrArg (invFun S) (congrArg Prod.fst h)
    have hd : L (x - base x) = L (y - base y) :=
      congrArg Subtype.val (enc.injective (congrArg Prod.snd h))
    rwa [map_sub, map_sub, hb, sub_left_inj] at hd

/--
id: F0004
from: [I0012, I0016]
keywords: [linear recovery, summary kernel, separating family]

A future family of exact reads that separates the admissible inputs forces
lossless retention, even for a nonlinear state or a restricted set of tables.
-/
theorem all_reads_iff {X Q Y : Type*} (S : X → A) (read : Q → X → Y)
    (sep : ∀ x y, (∀ q, read q x = read q y) → x = y) :
    (∀ q, FactorsThrough (read q) S) ↔ Injective S :=
  ⟨fun h x y he => sep x y fun q => h q he, fun h q => h.factorsThrough (read q)⟩

end Akita
