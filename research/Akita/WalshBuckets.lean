import Akita.WalshChoose
import Akita.Sparse

/-! I0718. Reuse one sign on a bounded number of input positions. -/
namespace Akita.WalshBuckets
open Finset WalshDistance WalshChoose
noncomputable section
variable {D U : Type} [Fintype D] {n : ℕ}

def loadAt (key : D → Cube n) (m : ℕ) :=
  ∀ a, (univ.filter fun i => key i=a).card≤m
def group (key : D → Cube n) (x : D → ℤ) : Cube n → ℤ :=
  fun a => ∑ i with key i=a, x i

/--
id: F5424
from: [I0718, F5404, E05152]
keywords: [sign buckets, zero padding, bounded load, Boolean labels]

Any number of sites up to the complete rectangular capacity fits.
-/
theorem room (m : ℕ) (fit : Fintype.card D≤2^n*m) :
    ∃ key : D → Cube n, loadAt key m := by
  have enough : Fintype.card D≤Fintype.card (Cube n × Fin m) := by
    simpa only [Fintype.card_prod,Cube,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin] using fit
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le enough
  refine ⟨fun i => (e i).1,fun a => ?_⟩
  have h : Set.InjOn (fun i => (e i).2) ↑(univ.filter fun i => (e i).1=a) := by
    intro i hi j hj same
    exact e.injective (Prod.ext (((mem_filter.mp hi).2).trans (mem_filter.mp hj).2.symm) same)
  rw [← card_image_of_injOn h]
  exact (card_le_univ _).trans_eq (Fintype.card_fin m)

/--
id: F5425
from: [I0054, I0718, F0069, F5419, E05152]
keywords: [grouped signs, sparse response, Walsh evaluation, repeated index]

Grouping by the Walsh index leaves every signed answer unchanged.
-/
theorem exactRead (key : D → Cube n) (x : D → ℤ) (a : Cube n) :
    H (group key x) a=∑ i, sign a (key i)*x i := by
  have h := Sparse.grouped key x (sign a)
  simpa only [Fold.response,Function.comp_apply,H,VisibleComponent.code,Int.cast_id,
    group,zsmul_eq_mul,mul_comm] using h.symm

/--
id: F5426
from: [I0718, F5424, E05152]
keywords: [bucket multiplicity, squared mass, Cauchy bound, grouped signs]

Load at most m multiplies the squared mass by at most m.
-/
theorem energy (key : D → Cube n) (m : ℕ) (h : loadAt key m) (x : D → ℤ) :
    (∑ a, group key x a^2)≤m*∑ i, x i^2 := by
  rw [← sum_fiberwise univ key (fun i => x i^2),mul_sum]
  apply sum_le_sum
  intro a _
  let s := univ.filter fun i => key i=a
  have cs : (∑ i ∈ s, x i)^2≤(s.card : ℤ)*∑ i ∈ s, x i^2 := by
    simpa using sum_mul_sq_le_sq_mul_sq s (fun _ => (1:ℤ)) x
  have le : (s.card : ℤ)≤m := by exact_mod_cast h a
  exact cs.trans (mul_le_mul_of_nonneg_right le (sum_nonneg fun _ _ => sq_nonneg _))

variable [Fintype U]
def select (key : D → Cube n) (x : U → D → ℤ) :=
  pick n (fun u => group key (x u))

/--
id: F5427
from: [I0718, F5423, F5425, F5426, E05152]
keywords: [simultaneous balancing, grouped signs, maximum response, shared index]

One deterministic choice controls every response after bounded
grouping. The signs use no information about the fresh test.
-/
theorem simultaneous (key : D → Cube n) (m : ℕ) (h : loadAt key m)
    (x : U → D → ℤ) (u : U) :
    (∑ i, sign (select key x) (key i)*x u i)^2≤m*∑ v, ∑ i, x v i^2 := by
  let y : Batch U n := fun v => group key (x v)
  rw [← exactRead]
  have le : H (y u) (pick n y)^2≤value y (pick n y) :=
    single_le_sum (f:=fun v => H (y v) (pick n y)^2) (fun _ _ => sq_nonneg _) (mem_univ u)
  refine (le.trans (selected y)).trans ?_
  rw [mul_sum]
  exact sum_le_sum fun v _ => energy key m h (x v)

end
end Akita.WalshBuckets
