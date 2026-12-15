import Akita.OrbitProjection
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.LinearAlgebra.Basis.Basic
import Mathlib.Algebra.Polynomial.Roots

/-! I0298. What an exact pre-draw state must retain if every signed
choice can be queried through a single scalar terminal. -/
namespace Akita.RotatedMasks
open Polynomial Finset Module
variable {F R : Type*} [Field F] [CommRing R] [Algebra F R] {m n : ℕ}

def exceptional (m : ℕ) (r : F) : Prop := r ≠ 0 ∧ ((r-1)/r)^m = -1

/--
id: F2086
from: [I0298, E02422]
keywords: [rotated mask, unit test, binomial, negacyclic convolution]

A nonunit linear factor requires a scalar root of the negacyclic equation.
-/
theorem factor (v : R) (r : F) (rel : v^m = -1) (ok : ¬exceptional m r) :
    IsUnit (algebraMap F R (1-r) + algebraMap F R r * v) := by
  by_cases h : r = 0
  · simp [h]
  let t := (r-1)/r
  have ht : t^m ≠ -1 := fun e => ok ⟨h,e⟩
  let f := algebraMap F R
  have hd : v - f t ∣ f (-1-t^m) := by
    rw [map_sub,map_neg,map_one,map_pow,← rel]
    exact sub_dvd_pow_sub_pow ..
  have u : IsUnit (v - f t) := isUnit_of_dvd_unit hd
    ((isUnit_iff_ne_zero.mpr (sub_ne_zero.mpr ht.symm)).map f)
  have eq : algebraMap F R (1-r) + algebraMap F R r * v = f r * (v-f t) := by
    rw [mul_sub, ← map_mul, show r*t = r-1 by unfold t; field_simp]
    change f (1-r) + f r * v = _
    rw [map_sub,map_sub]
    ring
  rw [eq]
  exact ((isUnit_iff_ne_zero.mpr h).map f).mul u

/--
id: F2087
from: [I0298]
keywords: [exceptional set, fractional linear map, polynomial root count]

There are at most m exceptional field elements for the given factor.
-/
theorem at_most (hm : 0 < m) (s : Finset F) (bad : ∀ r ∈ s, exceptional m r) :
    s.card ≤ m := by
  classical
  let g : F → F := fun r => (r-1)/r
  have inj : Set.InjOn g s := by
    intro a ha b hb e
    have h := (div_eq_div_iff (bad a ha).1 (bad b hb).1).mp e
    linear_combination h
  let p := (X^m + 1 : F[X])
  have h : p ≠ 0 := by
    intro z
    have e := congrArg (eval (0:F)) z
    simp [p,zero_pow hm.ne'] at e
  rw [← card_image_of_injOn inj]
  refine (card_le_card (t:=p.roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' _).trans ?_))
  · intro x hx
    obtain ⟨r,hr,rfl⟩ := mem_image.mp hx
    rw [Multiset.mem_toFinset,mem_roots h,IsRoot]
    simp [p,g,(bad r hr).2]
  · exact (natDegree_add_le ..).trans (max_le (natDegree_X_pow_le _) (by simp))

/--
id: F2088
from: [I0298, E02422]
keywords: [finite field, eighth power, quadratic extension, exceptional set]

A multiplicative group of order eight times an odd integer excludes
the scalar obstruction at all the earlier binary factors.
-/
theorem no_large [Fintype F] [NeZero (2:F)] (r : F) (hm : 0 < m)
    (eight : 8 ∣ m) (order : ∃ q : ℕ, Fintype.card F - 1 = 8*(2*q+1)) :
    ¬ exceptional m r := by
  rintro ⟨_,h⟩
  obtain ⟨q,hq⟩ := order
  obtain ⟨d,hd⟩ := eight
  let t := (r-1)/r
  have hn : t ≠ 0 := by
    intro e
    change t^m = -1 at h
    rw [e,zero_pow hm.ne'] at h
    exact neg_ne_zero.mpr one_ne_zero h.symm
  have e := FiniteField.pow_card_sub_one_eq_one t hn
  rw [hq] at e
  have k : (-1:F) = 1 := by
    calc
      _ = (-1:F)^(2*q+1) := by rw [pow_succ,pow_mul]; norm_num
      _ = (t^m)^(2*q+1) := by rw [← h]
      _ = (t^(8*(2*q+1)))^d := by rw [hd,← pow_mul,← pow_mul]; ring
      _ = 1 := by rw [e,one_pow]
  exact (NeZero.ne (2:F)) (by linear_combination -k)

/--
id: F2089
from: [I0298, F2088]
keywords: [Prime64Offset59, binary equality mask, signed rotations]

For the indicated extension order only the final two factors can be bad.
-/
theorem order [Fintype F] [NeZero (2:F)]
    (q : Fintype.card F = OrbitProjection.prime^2) (r : F) (d : ℕ) :
    ¬exceptional (2^(d+3)) r := by
  apply no_large r (by positivity) (pow_dvd_pow 2 (by omega : 3 ≤ d+3))
  rw [q]
  exact ⟨(OrbitProjection.prime^2 - 9)/16, by decide⟩

/--
id: F2090
from: [I0298, F2086, F2089]
keywords: [equality polynomial, full rank, tensor mask, negacyclic orbit]

The product mask for a binary orbit is a unit if the last two
factors avoid their scalar exceptions. The indexing starts at
the highest binary place, with its factor of order four.
-/
theorem product [Fintype F] [NeZero (2:F)] (q : Fintype.card F = OrbitProjection.prime^2)
    (r : ℕ → F) (v : ℕ → R) (s : Finset ℕ)
    (rel : ∀ i ∈ s, (v i)^(2^(i+1)) = -1)
    (a : ¬exceptional 2 (r 0)) (b : ¬exceptional 4 (r 1)) :
    IsUnit (∏ i ∈ s, (algebraMap F R (1-r i) + algebraMap F R (r i) * v i)) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert i s hi ih =>
    rw [prod_insert hi]
    refine (factor _ _ (rel i (mem_insert_self ..)) ?_).mul
      (ih (fun j hj => rel j (mem_insert_of_mem hj)))
    rcases i with _|_|i
    · exact a
    · exact b
    · exact order q (r _) i

section Basis
variable [NeZero n]

private theorem coord_shift (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1) (i j : Fin n) :
    b.coord 0 (u^(n-i.val) * b j) = if i=j then -1 else 0 := by
  rw [power j,← pow_add]
  by_cases e : i = j
  · subst j
    rw [if_pos rfl,Nat.sub_add_cancel i.isLt.le,rel,
      show (-1:R) = -b 0 by rw [power]; simp]
    simp [Basis.coord_apply]
  rw [if_neg e]
  rcases lt_or_gt_of_ne (show i.val ≠ j.val from mt Fin.ext e) with h|h
  · let k : Fin n := ⟨j.val-i.val,by omega⟩
    have nz : k ≠ 0 := by
      intro e
      have hz : k.val = 0 := congrArg Fin.val e
      dsimp [k] at hz
      omega
    rw [show n-i.val+j.val = n+k.val by dsimp [k]; omega,
      pow_add,rel,← power k]
    simp [Basis.coord_apply,nz]
  · let k : Fin n := ⟨n-i.val+j.val,by omega⟩
    have nz : k ≠ 0 := by
      intro e
      have hz : k.val = 0 := congrArg Fin.val e
      dsimp [k] at hz
      omega
    change b.coord 0 (u^k.val) = 0
    rw [← power k]
    simp [Basis.coord_apply,nz]

/--
id: F2091
from: [I0298]
keywords: [coefficient extraction, constant term, negacyclic orbit]

Reading the constant term after n−i signed shifts gives the
negative of the coefficient at i, including at index zero.
-/
theorem coordinate (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1) (i : Fin n) (x : R) :
    b.coord 0 (u^(n-i.val) * x) = -(b.repr x i) := by
  calc
    _ = b.coord 0 (u^(n-i.val) * (∑ j, b.repr x j • b j)) := by rw [b.sum_repr]
    _ = _ := by
      simp only [mul_sum,mul_smul_comm,map_sum,map_smul,coord_shift b u power rel]
      simp

variable {I C T : Type*} [Fintype I]

/--
id: F2092
from: [I0298, F0006, F2091]
keywords: [signed fork, linear functional, response difference, scalar query]

Two sign choices recover one coefficient of the masked original row.
-/
theorem isolate (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1)
    (c d : I → R) (j : I) (same : ∀ l, l ≠ j → c l = d l)
    (i : Fin n) (step : c j-d j = 2*u^(n-i.val)) (z : R) (x : I → R) :
    b.coord 0 (z*Fold.response c x) - b.coord 0 (z*Fold.response d x) =
    -(2 : F) * b.repr (z*x j) i := by
  rw [← map_sub,← mul_sub,Fold.response_sub c d j same,step,smul_eq_mul]
  rw [show z*(2*u^(n-i.val)*x j) = u^(n-i.val)*(z*x j) + u^(n-i.val)*(z*x j) by ring]
  rw [map_add,coordinate b u power rel]
  ring

/--
id: F2093
from: [I0298, F2092]
keywords: [state lower bound, partial evaluation, scalar terminal, exact recovery]

Even a scalar contraction requires an injective pre-draw state if
the mask is a unit and every single sign change is available.
The state can be nonlinear and the original rows can be restricted.
-/
theorem necessary [NeZero (2:F)] (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1)
    (draw : C → I → R)
    (fork : ∀ j i, ∃ c d, (∀ l, l ≠ j → draw c l = draw d l) ∧
      draw c j - draw d j = 2*u^(n-(i : Fin n).val))
    (z : R) (unit : IsUnit z) {A : Type*} (x : A → I → R) (keep : A → T)
    (read : T → C → F)
    (full : ∀ a c, read (keep a) c = b.coord 0 (z*Fold.response (draw c) (x a)))
    {a a' : A} (eq : keep a = keep a') : x a = x a' := by
  funext j
  apply unit.mul_right_inj.mp
  apply b.repr.injective
  ext i
  obtain ⟨c,d,same,step⟩ := fork j i
  have check (y : A) := isolate b u power rel (draw c) (draw d) j same i step z (x y)
  have h := check a
  rw [← full,← full,eq,full,full,check a'] at h
  exact (mul_left_cancel₀ (neg_ne_zero.mpr (NeZero.ne (2:F))) h).symm

/--
id: F2094
from: [I0298, F2093]
keywords: [response state size, unrestricted rows, field cardinality]

Unrestricted rows require at least one state per vector of all
their field coefficients in this exact-query model.
-/
theorem states [NeZero (2:F)] [Fintype F] [Fintype T] [Fintype R]
    (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1)
    (draw : C → I → R)
    (fork : ∀ j i, ∃ c d, (∀ l, l ≠ j → draw c l = draw d l) ∧
      draw c j - draw d j = 2*u^(n-(i : Fin n).val))
    (z : R) (unit : IsUnit z) (keep : (I → R) → T) (read : T → C → F)
    (full : ∀ a c, read (keep a) c = b.coord 0 (z*Fold.response (draw c) a)) :
    Fintype.card F ^ (n * Fintype.card I) ≤ Fintype.card T := by
  classical
  have inj : Function.Injective keep := fun _ _ h =>
    necessary b u power rel draw fork z unit id keep read full h
  have h := Fintype.card_le_of_injective keep inj
  rw [Fintype.card_fun,Fintype.card_congr b.equivFun.toEquiv,Fintype.card_fun,
    Fintype.card_fin,← pow_mul] at h
  exact h

end Basis
end Akita.RotatedMasks
