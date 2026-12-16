import Akita.PanelProduct
import Mathlib.LinearAlgebra.TensorProduct.Basis
import Mathlib.RingTheory.TensorProduct.Basic

/-! I0381. Packed row and token panels. The tensor target
is only a module for the two independent actions. -/
namespace Akita.PanelTensor
open TensorProduct Fold
attribute [local instance] Algebra.TensorProduct.rightAlgebra
noncomputable section
variable {K A C I J H L T : Type*} [Field K] [CommRing A] [CommRing C]
  [Algebra K A] [Algebra K C] [Fintype H] [Fintype L]
abbrev Right (H I L C : Type*) := (H → C) × (I → L → C)

/--
id: F2605
from: [I0381, F2603, E02731]
keywords: [tensor product, token ring, right action, packed panels]

The second action on a pure tensor affects only token lanes. -/
theorem right (x : A) (y c : C) : c • (x ⊗ₜ[K] y) = x ⊗ₜ[K] (c*y) := by
  rw [Algebra.smul_def,Algebra.TensorProduct.right_algebraMap_apply,
    Algebra.TensorProduct.tmul_mul_tmul,one_mul]

def product (K : Type*) [Field K] [Algebra K A] [Algebra K C] :
    (H → A) →ₗ[A] Right H I L C →ₗ[C] A ⊗[K] C :=
  LinearMap.mk₂' A C (fun w x => ∑ k, w k ⊗ₜ[K] x.1 k)
    (by intros; simp [add_tmul,Finset.sum_add_distrib])
    (by intros; simp only [Pi.smul_apply,Finset.smul_sum,smul_tmul'])
    (by intros; simp [tmul_add,Finset.sum_add_distrib])
    (by intros; simp [Finset.smul_sum,right])

def output (e : Module.Basis L K A) (i : I) : Right H I L C →ₗ[C] A ⊗[K] C where
  toFun := fun y => ∑ l, e l ⊗ₜ[K] y.2 i l
  map_add' := by intros; simp [tmul_add,Finset.sum_add_distrib]
  map_smul' := by intros; simp [Finset.smul_sum,right]

variable (e : Module.Basis L K A) (f : Module.Basis T K C)

omit [Fintype L] in
/--
id: F2606
from: [I0381, F0180, F2105, F2605, E02731]
keywords: [matrix entry, tensor basis, outer product, channel dot product]

Each coordinate of the product is exactly one channel dot product. -/
theorem entry (w : H → A) (x : Right H I L C) (l : L) (t : T) :
    (e.tensorProduct f).repr (product K w x) (l,t) =
      ∑ k, e.repr (w k) l * f.repr (x.1 k) t := by
  change (e.tensorProduct f).repr (∑ k, w k ⊗ₜ[K] x.1 k) (l,t) = _
  simp [map_sum,Finsupp.finset_sum_apply,mul_comm]

omit [Fintype H] in
/--
id: F2607
from: [I0381, F2605, E02731]
keywords: [output selection, tensor coordinates, token packing]

An output block selects exactly its own physical rows. -/
theorem selectRow (x : Right H I L C) (i : I) (l : L) (t : T) :
    (e.tensorProduct f).repr (output e i x) (l,t) = f.repr (x.2 i l) t := by
  classical
  change (e.tensorProduct f).repr (∑ j, e j ⊗ₜ[K] x.2 i j) (l,t) = _
  simp [map_sum,Finsupp.finset_sum_apply,Finsupp.single_apply,mul_ite]

/--
id: F2608
from: [I0381, F2604, F2606, F2607, E02731]
keywords: [matrix multiplication, tensor response, coefficient equality, dense output]

The exact source relation in the two-axis extraction is
equivalent to the original indexed field equations. -/
theorem original (w : I → H → A) (x : J → Right H I L C) :
    (∀ i j, product K (w i) (x j) = output e i (x j)) ↔
    (∀ i j l t, (∑ k, e.repr (w i k) l * f.repr ((x j).1 k) t) =
      f.repr ((x j).2 i l) t) := by
  constructor
  · intro h i j l t
    rw [← entry e f, h, selectRow e f]
  intro h i j
  apply (e.tensorProduct f).ext_elem
  rintro ⟨l,t⟩
  rw [entry e f,selectRow e f,h]

/--
id: F2609
from: [I0381, F2603, F2608, E02731]
keywords: [honest panel Fold, independent ring actions, matrix multiplication]

The two ring-linear maps meet the honest panel test for
arbitrary challenge vectors whenever all field entries match. -/
theorem honest [Fintype I] [Fintype J] (w : I → H → A) (x : J → Right H I L C)
    (a : I → A) (b : J → C)
    (h : ∀ i j l t, (∑ k, e.repr (w i k) l * f.repr ((x j).1 k) t) =
      f.repr ((x j).2 i l) t) :
    product K (response a w) (response b x) = response a (output e) (response b x) :=
  PanelProduct.honest (product K) (output e) w x a b ((original e f w x).mpr h)

omit [Fintype L] in
/--
id: F2610
from: [I0381, F2606, F2608, E02727, E02731]
keywords: [one-hot counterexample, commutative product, swapped factors, tensor rank]

Ordinary multiplication in one copy loses a difference of
two one-hot outer products. -/
theorem collapse (i j : L) (ne : i≠j) :
    e i * e j = e j * e i ∧ e i ⊗ₜ[K] e j ≠ e j ⊗ₜ[K] e i := by
  classical
  refine ⟨mul_comm _ _,fun eq => ?_⟩
  have h := congrArg (fun p => (e.tensorProduct e).repr p (i,j)) eq
  simp [ne,Ne.symm ne] at h

end
end Akita.PanelTensor
