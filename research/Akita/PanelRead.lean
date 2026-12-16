import Akita.PanelTensor
import Akita.Reciprocals

/-! I0382. Late independent linear readings of bound responses.
The tensor target need not be built by the honest prover. -/
namespace Akita.PanelRead
open TensorProduct Finset PanelTensor Fold
attribute [local instance] Algebra.TensorProduct.rightAlgebra
noncomputable section
variable {K F A C H I L T : Type*} [Field K] [Field F] [CommRing A] [CommRing C]
  [Algebra K A] [Algebra K C] [Fintype H] [Fintype I] [Fintype L] [Fintype T]
  (e : Module.Basis L K A) (f : Module.Basis T K C) (ι : K →+* F)

def mask (u : L → F) (x : A) := ∑ l, u l * ι (e.repr x l)

def value (u : L → F) (v : T → F) (p : A ⊗[K] C) :=
  ∑ l, u l * ∑ t, v t * ι ((e.tensorProduct f).repr p (l,t))

def dot (u : L → F) (v : T → F) (w : H → A) (y : Right H I L C) :=
  ∑ k, mask e ι u (w k)*mask f ι v (y.1 k)

def read (u : L → F) (v : T → F) (a : I → A) (y : Right H I L C) :=
  ∑ i, ∑ l, mask e ι u (a i*e l)*mask f ι v (y.2 i l)

/--
id: F2611
from: [I0382, F2606, E02727, E02733]
keywords: [pure tensor, rank-one projection, extension field, separated masks]

One rank-one reading of a pure tensor factors even when
the masks use a larger field. -/
theorem factor (u : L → F) (v : T → F) (x : A) (y : C) :
    value e f ι u v (x ⊗ₜ[K] y) = mask e ι u x * mask f ι v y := by
  unfold value mask
  rw [sum_mul]
  refine sum_congr rfl fun l _ => ?_
  rw [mul_sum,mul_sum]
  refine sum_congr rfl fun t _ => ?_
  rw [Module.Basis.tensorProduct_repr_tmul_apply,smul_eq_mul,map_mul]
  ring

/--
id: F2612
from: [I0382, F2611, E02733]
keywords: [rank-one reading, additive contraction, tensor sum]

A sum can be read before assembly. -/
theorem terms (u : L → F) (v : T → F) (p : H → A ⊗[K] C) :
    value e f ι u v (∑ k, p k) = ∑ k, value e f ι u v (p k) := by
  simp only [value,map_sum,Finsupp.finset_sum_apply,mul_sum]
  rw [sum_comm (f:=fun k l => ∑ t, u l * (v t * ι ((e.tensorProduct f).repr (p k) (l,t))))]
  exact sum_congr rfl fun _ _ => sum_comm

omit [Fintype I] in
/--
id: F2613
from: [I0382, F0943, F2606, F2611, F2612, E02733]
keywords: [channel contraction, late dot product, packed weights]

After the two responses have been fixed, the left reading
needs only one scalar dot product of width h. -/
theorem left (u : L → F) (v : T → F) (w : H → A) (y : Right H I L C) :
    value e f ι u v (product K w y)=dot e f ι u v w y := by
  change value e f ι u v (∑ k, w k ⊗ₜ[K] y.1 k) = _
  rw [terms]
  exact sum_congr rfl fun _ _ => factor e f ι u v _ _

omit [Fintype H] in
/--
id: F2614
from: [I0382, F0005, F2607, F2611, F2612, E02727, E02733]
keywords: [dual mask, shifted output, adjoint, right response]

The row coefficients for the output are the readings of
publicly shifted basis vectors. No unknown convolution remains. -/
theorem right (u : L → F) (v : T → F) (a : I → A) (y : Right H I L C) :
    value e f ι u v (response a (output e) y)=read e f ι u v a y := by
  have eq : response a (output e) y =
      ∑ i, ∑ l, (a i*e l) ⊗ₜ[K] y.2 i l := by
    simp only [response,LinearMap.sum_apply,LinearMap.smul_apply]
    refine sum_congr rfl fun i _ => ?_
    change a i • (∑ l, e l ⊗ₜ[K] y.2 i l) = _
    simp only [smul_sum,smul_tmul',smul_eq_mul]
  rw [eq,terms]
  refine sum_congr rfl fun i _ => ?_
  rw [terms]
  exact sum_congr rfl fun _ _ => factor e f ι u v _ _

/--
id: F2615
from: [I0382, F0946, F0947, F2604, F2608, F2613, F2614, E02733]
keywords: [Freivalds, conditional error, binding order, extension field, rank-one test]

Every fixed nonzero response discrepancy passes the contracted
test with probability at most two over the mask field size. -/
theorem missed [DecidableEq L] [DecidableEq T] [Fintype F] [DecidableEq F]
    (a : I → A) (w : H → A) (y : Right H I L C)
    (bad : product K w y≠response a (output e) y)
    (ok : Finset ((T → F) × (L → F)))
    (check : ∀ r ∈ ok, dot e f ι r.2 r.1 w y=read e f ι r.2 r.1 a y) :
    Suffix.bound (Suffix.Q F) 2 ok := by
  let p := product K w y
  let q := response a (output e) y
  let b := e.tensorProduct f
  let d := fun l t => ι (b.repr p (l,t)) - ι (b.repr q (l,t))
  obtain ⟨l,t,h⟩ : ∃ l t, d l t≠0 := by
    by_contra! n
    apply bad
    apply b.ext_elem
    rintro ⟨l,t⟩
    exact ι.injective (sub_eq_zero.mp (n l t))
  apply Reciprocals.rankOne 0 d l t h
  intro r hr
  rw [zero_add]
  have c := check r hr
  rw [← left,← right] at c
  simp only [d,mul_sub,sum_sub_distrib]
  exact sub_eq_zero.mpr c

end
end Akita.PanelRead
