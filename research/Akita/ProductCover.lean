import Akita.Recovery
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.Tactic.LinearCombination
import Mathlib.Algebra.Field.ZMod

/-! I0664. All product requirements concern the same complete affine
fiber. Additional observations may be arbitrary linear forms. -/
namespace Akita.ProductCover
open Module LinearMap
noncomputable section

variable {F V W U I : Type*} [Field F] [AddCommGroup V] [Module F V]
  [AddCommGroup W] [Module F W] [AddCommGroup U] [Module F U]

def affine (K : Submodule F V) (x : V) (f : V → F) :=
  ∃ l : V →ₗ[F] F, ∀ u ∈ K, f (x+u) = f x+l u

/--
id: F4545
from: [I0664, F1960, E04721]
keywords: [vanishing product, kernel direction, union of subspaces, common factor]

The choice of a zero factor can be made once for the whole subspace.
No assumption about the cardinality of the field is needed here.
-/
theorem oneSide (K : Submodule F V) (a b : V →ₗ[F] F)
    (zero : ∀ u ∈ K, a u*b u = 0) : K ≤ ker a ∨ K ≤ ker b := by
  by_cases left : K ≤ ker a
  · exact Or.inl left
  right
  have ex : ∃ u ∈ K, a u ≠ 0 := by
    by_contra! h
    exact left fun u hu => mem_ker.mpr (h u hu)
  obtain ⟨u,hu,au⟩ := ex
  have bu := (mul_eq_zero.mp (zero u hu)).resolve_left au
  intro v hv
  apply mem_ker.mpr
  by_contra bv
  have av := (mul_eq_zero.mp (zero v hv)).resolve_right bv
  have bad := zero (u+v) (K.add_mem hu hv)
  rw [map_add,map_add,av,bu,add_zero,zero_add] at bad
  exact mul_ne_zero au bv bad

/--
id: F4546
from: [I0664, F4545, E04721]
keywords: [affine fiber, product of linear forms, field size, conditional linearity]

A scalar other than zero and one suffices even in characteristic
two. Affinity on just one whole fiber forces a recoverable factor.
-/
theorem product (K : Submodule F V) (x : V) (a b : V →ₗ[F] F)
    (t : F) (nz : t ≠ 0) (ne : t ≠ 1) :
    affine K x (fun y => a y*b y) ↔ K ≤ ker a ∨ K ≤ ker b := by
  constructor
  · rintro ⟨l,h⟩
    apply oneSide
    intro u hu
    have s := h u hu
    have r := h (t • u) (K.smul_mem t hu)
    simp only [map_add,map_smul,smul_eq_mul] at s r
    have idn : (t*(t-1))*(a u*b u) = 0 := by linear_combination r - t*s
    exact (mul_eq_zero.mp idn).resolve_left (mul_ne_zero nz (sub_ne_zero.mpr ne))
  · rintro (ha|hb)
    · refine ⟨a x • b,fun u hu => ?_⟩
      simp [map_add,mem_ker.mp (ha hu),mul_add]
    · refine ⟨b x • a,fun u hu => ?_⟩
      simp only [map_add,mem_ker.mp (hb hu),add_zero,LinearMap.smul_apply,smul_eq_mul]
      ring

/--
id: F4547
from: [I0664, E04721]
keywords: [binary field, repeated factor, Frobenius square, boundary example]

Over the binary field the square of the unobserved coordinate
is already linear on the whole space.
-/
theorem binary :
    affine (F:=ZMod 2) (V:=ZMod 2) (⊤ : Submodule (ZMod 2) (ZMod 2)) 0 (fun y => y*y) ∧
      ¬ (⊤ : Submodule (ZMod 2) (ZMod 2)) ≤ ker (LinearMap.id (R:=ZMod 2) (M:=ZMod 2)) := by
  constructor
  · have sq : ∀ y : ZMod 2, y*y = y := by decide
    exact ⟨LinearMap.id,fun u _ => by simp [sq]⟩
  · intro h
    have e : (1 : ZMod 2) = 0 := mem_ker.mp (h (show (1 : ZMod 2) ∈ (⊤ : Submodule (ZMod 2) (ZMod 2)) from trivial))
    exact one_ne_zero e

def cost (S : V →ₗ[F] W) (L : V →ₗ[F] U) := finrank F (range (L.domRestrict (ker S)))

/--
id: F4548
from: [I0664, F0002, F0003, F1917, F2199, F2527, E04721]
keywords: [conditional rank, observation budget, linear extension, residual dimension]

The extra observations need only encode variations invisible in S.
Extend coordinates of their image from the kernel to the full space.
-/
theorem budget [Module.Finite F V] (S : V →ₗ[F] W) (L : V →ₗ[F] U) (k : ℕ) :
    (∃ m : ℕ, m ≤ k ∧ ∃ T : V →ₗ[F] (Fin m → F), ker (S.prod T) ≤ ker L) ↔
      cost S L ≤ k := by
  let A := L.domRestrict (ker S)
  constructor
  · rintro ⟨m,mk,T,le⟩
    let B := T.domRestrict (ker S)
    rw [ker_prod] at le
    have h : ker B ≤ ker A := fun v hv => le (show v.val ∈ ker S ⊓ ker T from ⟨v.property,hv⟩)
    have km := Submodule.finrank_mono h
    have a := A.finrank_range_add_finrank_ker
    have b := B.finrank_range_add_finrank_ker
    have r := B.range.finrank_le
    rw [finrank_pi,Fintype.card_fin] at r
    change finrank F A.range ≤ k
    omega
  · intro limit
    let e := (Module.finBasis F A.range).equivFun
    let t := e.toLinearMap.comp A.rangeRestrict
    obtain ⟨T,same⟩ := t.exists_extend
    refine ⟨cost S L,limit,T,?_⟩
    rw [ker_prod]
    intro v hv
    let u : ker S := ⟨v,hv.1⟩
    have z : t u = 0 := by rw [← same]; exact mem_ker.mp hv.2
    have w : A.rangeRestrict u = 0 := e.injective (z.trans (map_zero e).symm)
    exact mem_ker.mpr (congrArg Subtype.val w)

def bundle (a : I → V →ₗ[F] F) (C : Set I) : V →ₗ[F] (C → F) :=
  LinearMap.pi fun i => a i.val

def covers (E : I → I → Prop) (C : Set I) := ∀ i j, E i j → i ∈ C ∨ j ∈ C

def ready (S : V →ₗ[F] W) (x : V) (a : I → V →ₗ[F] F) (E : I → I → Prop) :=
  ∀ i j, E i j → affine (ker S) x (fun y => a i y*a j y)

/--
id: F4549
from: [I0664, F0002, F4546, E04696]
keywords: [linear decoder, vertex cover, product graph, affine continuation]

A single decoder for some vertex cover exists exactly when the
individual product tests are all affine on the specified fiber.
-/
theorem decoder (S : V →ₗ[F] W) (x : V) (a : I → V →ₗ[F] F)
    (E : I → I → Prop) (t : F) (nz : t ≠ 0) (ne : t ≠ 1) :
    ready S x a E ↔ ∃ C : Set I, covers E C ∧
      ∃ D : W →ₗ[F] (C → F), D.comp S = bundle a C := by
  constructor
  · intro h
    let C := {i | ker S ≤ ker (a i)}
    refine ⟨C,fun i j e => (product _ _ _ _ t nz ne).mp (h i j e),
      (linear_recovery_iff S _).mpr ?_⟩
    intro v hv
    apply mem_ker.mpr
    exact funext fun i => mem_ker.mp (i.property hv)
  · rintro ⟨C,hit,d⟩
    have le := (linear_recovery_iff S _).mp d
    have known (i : I) (hi : i ∈ C) : ker S ≤ ker (a i) :=
      fun _ hv => mem_ker.mpr (congrFun (mem_ker.mp (le hv)) ⟨i,hi⟩)
    intro i j e
    exact (product _ _ _ _ t nz ne).mpr ((hit i j e).imp (known i) (known j))

/--
id: F4550
from: [I0664, F0002, F4548, F4549, E04696]
keywords: [optimal linear disclosure, conditional rank, vertex cover, terminal observation]

Arbitrary mixtures in the observations cannot beat the joint
conditional rank of a cheapest cover. Every such budget is attainable.
-/
theorem optimum [Module.Finite F V] (S : V →ₗ[F] W) (x : V)
    (a : I → V →ₗ[F] F) (E : I → I → Prop) (t : F) (nz : t ≠ 0) (ne : t ≠ 1) (k : ℕ) :
    (∃ m : ℕ, m ≤ k ∧ ∃ T : V →ₗ[F] (Fin m → F), ready (S.prod T) x a E) ↔
      ∃ C : Set I, covers E C ∧ cost S (bundle a C) ≤ k := by
  constructor
  · rintro ⟨m,h,T,ok⟩
    obtain ⟨C,hit,D⟩ := (decoder _ _ _ _ t nz ne).mp ok
    exact ⟨C,hit,(budget _ _ _).mp ⟨m,h,T,(linear_recovery_iff _ _).mp D⟩⟩
  · rintro ⟨C,hit,le⟩
    obtain ⟨m,h,T,ok⟩ := (budget _ _ _).mpr le
    exact ⟨m,h,T,(decoder _ _ _ _ t nz ne).mpr
      ⟨C,hit,(linear_recovery_iff _ _).mpr ok⟩⟩

end
end Akita.ProductCover
