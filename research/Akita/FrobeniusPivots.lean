import Akita.TwistedChannels
import Mathlib.Algebra.Module.ZMod
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-! I0384. The kernel of a nontrivial lag polynomial and
the number of short coordinates determining a bad symbol. -/
namespace Akita.FrobeniusPivots
open Polynomial Module Finset
noncomputable section
variable {p s : ℕ} {E I : Type*} [Field E] [Fact p.Prime]

def poly (p : ℕ) (u : Fin (s+1) → E) : E[X] :=
  ∑ i, C (u i) * X^(p^i.val)

/--
id: F2620
from: [I0384, F2616, F2617, E02736, E02740]
keywords: [linearized polynomial, Frobenius, degree bound, nonzero coefficient]

A prescribed false coefficient cannot vanish formally
among the distinct prime-power exponents. -/
theorem degree (p : ℕ) [Fact p.Prime] (u : Fin (s+1) → E)
    (i : Fin (s+1)) (bad : u i≠0) :
    poly p u ≠ 0 ∧ (poly p u).natDegree ≤ p^s := by
  have hp : p.Prime := Fact.out
  constructor
  · have coeff : (poly p u).coeff (p^i.val) = u i := by
      unfold poly
      rw [finset_sum_coeff,sum_eq_single i]
      · simp
      · intro j _ ne
        rw [coeff_C_mul_X_pow,if_neg]
        exact fun h => ne (Fin.ext (Nat.pow_right_injective hp.two_le h.symm))
      simp
    intro eq
    exact bad (by rw [← coeff,eq,coeff_zero])
  refine natDegree_sum_le_of_forall_le _ _ fun j _ => ?_
  exact (natDegree_C_mul_le _ _).trans ((natDegree_X_pow_le _).trans
    (Nat.pow_le_pow_right hp.pos (Nat.le_of_lt_succ j.isLt)))

variable [CharP E p]
local instance : Algebra (ZMod p) E := ZMod.algebra E p

def linear (p : ℕ) [Fact p.Prime] [CharP E p] (u : Fin (s+1) → E) : E →ₗ[ZMod p] E where
  toFun := fun x => ∑ i, iterateFrobenius E p i.val x * u i
  map_add' := by intros; simp [add_mul,sum_add_distrib]
  map_smul' := by
    intro c x
    simp only [RingHom.id_apply,ZMod.map_smul,Finset.smul_sum]
    exact sum_congr rfl fun i _ => smul_mul_assoc c _ _

/--
id: F2621
from: [I0384, F2620, E02736, E02740]
keywords: [Gabidulin, prime field, kernel dimension, linearized polynomial]

A nonzero linearized polynomial of largest index at most s
has kernel dimension at most s over the prime field. -/
theorem dimension [Fintype E] (u : Fin (s+1) → E)
    (i : Fin (s+1)) (bad : u i≠0) :
    finrank (ZMod p) (LinearMap.ker (linear p u)) ≤ s := by
  classical
  obtain ⟨nz,deg⟩ := degree p u i bad
  have hp : p.Prime := Fact.out
  let W := LinearMap.ker (linear p u)
  have small : Fintype.card W ≤ p^s := by
    rw [Fintype.card_subtype]
    refine (card_le_degree_of_subset_roots (p:=poly p u) ?_).trans deg
    intro x hx
    have h : (linear p u) x=0 := LinearMap.mem_ker.mp
      (mem_filter.mp (show x ∈ univ.filter fun x => x ∈ W from hx)).2
    apply (mem_roots nz).mpr
    change (poly p u).eval x=0
    change (∑ j, iterateFrobenius E p j.val x*u j)=0 at h
    simp only [poly,eval_finset_sum,eval_mul,eval_C,eval_pow,eval_X]
    rw [← h]
    exact sum_congr rfl fun j _ => mul_comm _ _
  rw [Module.card_eq_pow_finrank (K:=ZMod p),ZMod.card] at small
  exact (Nat.pow_le_pow_iff_right hp.one_lt).mp small

variable {K M : Type*} [Field K] [AddCommGroup M] [Module K M] [FiniteDimensional K M]

/--
id: F2622
from: [I0384, F2621, E02740]
keywords: [pivot coordinates, subspace, separating family, kernel dimension]

In any separating family, at most dim(W) coordinates
suffice to separate all points of W. -/
theorem pivots (c : I → M →ₗ[K] K)
    (full : ∀ x, (∀ i, c i x=0) → x=0) (W : Submodule K M) :
    ∃ a : Finset I, a.card ≤ finrank K W ∧
      ∀ x ∈ W, (∀ i ∈ a, c i x=0) → x=0 := by
  classical
  suffices ∀ n : ℕ, ∀ V : Submodule K M, finrank K V ≤ n →
      ∃ a : Finset I, a.card ≤ finrank K V ∧ ∀ x ∈ V, (∀ i ∈ a, c i x=0) → x=0
      from this _ W le_rfl
  intro n
  induction n with
  | zero =>
    intro V rank
    have h := Submodule.finrank_eq_zero.mp (Nat.eq_zero_of_le_zero rank)
    subst V
    exact ⟨∅,by simp,fun _ hx _ => (Submodule.mem_bot K).mp hx⟩
  | succ n ih =>
    intro V rank
    by_cases hv : V=⊥
    · subst V
      exact ⟨∅,by simp,fun _ hx _ => (Submodule.mem_bot K).mp hx⟩
    obtain ⟨x,hx,h⟩ := SetLike.exists_of_lt (bot_lt_iff_ne_bot.mpr hv)
    obtain ⟨j,hj⟩ : ∃ j, c j x≠0 := by
      by_contra! none
      exact h ((Submodule.mem_bot K).mpr (full x none))
    let U := V ⊓ LinearMap.ker (c j)
    have lt : U < V := lt_of_le_not_ge inf_le_left
      (fun a => hj (LinearMap.mem_ker.mp (a hx).2))
    have dim := Submodule.finrank_lt_finrank_of_lt lt
    obtain ⟨a,len,sep⟩ := ih U (by omega)
    refine ⟨insert j a,(card_insert_le ..).trans (by omega),?_⟩
    intro y hy val
    exact sep y ⟨hy,LinearMap.mem_ker.mpr (val j (mem_insert_self ..))⟩
      fun i hi => val i (mem_insert_of_mem hi)

/--
id: F2623
from: [I0384, F2621, F2622, E02736, E02740]
keywords: [Frobenius root, coordinate restriction, small alphabet, pairwise separation]

All roots of a false lag polynomial can be distinguished
in at most s coordinates of any chosen basis. -/
theorem separate [Fintype E] (b : Basis I (ZMod p) E) (u : Fin (s+1) → E)
    (i : Fin (s+1)) (bad : u i≠0) :
    ∃ a : Finset I, a.card ≤ s ∧ ∀ x y : E, linear p u x=0 → linear p u y=0 →
      (∀ j ∈ a, b.repr x j=b.repr y j) → x=y := by
  obtain ⟨a,ha,sep⟩ := pivots b.coord
    (fun x e => b.ext_elem (by simpa using e)) (LinearMap.ker (linear p u))
  refine ⟨a,ha.trans (dimension u i bad),?_⟩
  intro x y hx hy eq
  apply sub_eq_zero.mp
  apply sep
  · rw [LinearMap.mem_ker,map_sub,hx,hy,sub_self]
  intro j hj
  rw [map_sub]
  exact sub_eq_zero.mpr (eq j hj)

end
end Akita.FrobeniusPivots
