import Akita.Paired

/-! Reuse a draw across separately checked responses by assigning global
challenge slots to local blocks. Within one response all inputs range freely.
A schedule may refer to only a subset of the global slots. -/

namespace Akita.Fold
open Function

variable {I K R X : Type*} [Ring R]

/--
id: F0026
from: [I0044, F0007]
keywords: [challenge schedule, Fold, local forks]

Distinct slots within a response are necessary and sufficient to
induce a unit-difference fork at each local block from global forks.
-/
theorem local_forks_iff [Nontrivial R] (slot : I → K) (allowed : (K → R) → Prop)
    (forks : ∀ k, ∃ c d, allowed c ∧ allowed d ∧
      (∀ j, j ≠ k → c j = d j) ∧ IsUnit (c k - d k)) :
    (∀ i, ∃ c d, allowed c ∧ allowed d ∧
      (∀ j, j ≠ i → c (slot j) = d (slot j)) ∧ IsUnit (c (slot i) - d (slot i))) ↔
      Injective slot := by
  constructor
  · intro h i j e
    by_contra ne
    obtain ⟨c, d, _, _, off, unit⟩ := h j
    exact unit.ne_zero (sub_eq_zero.mpr (e ▸ off i ne))
  · intro h i
    obtain ⟨c, d, hc, hd, off, unit⟩ := forks (slot i)
    exact ⟨c, d, hc, hd, fun j hj => off (slot j) (h.ne hj), unit⟩

variable [AddCommGroup X] [Module R X]

/--
id: F0027
from: [I0044, F0009, F0026]
keywords: [challenge schedule, Fold, repeated slots]

A repeated slot makes two different one-block inputs indistinguishable
for every draw. With injective slots and global forks every input is separated.
-/
theorem separates_iff [Fintype I] [Nontrivial R] [Nontrivial X]
    (slot : I → K) (allowed : (K → R) → Prop)
    (forks : ∀ k, ∃ c d, allowed c ∧ allowed d ∧
      (∀ j, j ≠ k → c j = d j) ∧ IsUnit (c k - d k)) :
    (∀ x y : I → X, (∀ c, allowed c →
      response (c ∘ slot) x = response (c ∘ slot) y) → x = y) ↔ Injective slot := by
  classical
  constructor
  · intro h i j e
    by_contra ne
    obtain ⟨v, hv⟩ := exists_ne (0 : X)
    have eq := h (Pi.single i v) (Pi.single j v) (by
      intro c _
      simp [response, Pi.single_apply, smul_ite, e])
    exact hv (by simpa [Pi.single_apply, ne] using congrFun eq i)
  · intro h x y eq
    funext i
    obtain ⟨c, d, hc, hd, off, unit⟩ := (local_forks_iff slot allowed forks).mpr h i
    exact fork_eq (c := c ∘ slot) (d := d ∘ slot) off unit (eq c hc) (eq d hd)

/--
id: F0028
from: [I0044, F0010, F0021, F0026]
keywords: [challenge schedule, Fold, shared challenge]

For a fixed family of residuals, one nonzero block suffices for the
1/q bound on accepting all checks. The same global slot may occur in several
checks. No independence between the outcomes of the checks is assumed.
-/
theorem shared_count {G C : Type*} {B : G → Type*} [∀ g, Fintype (B g)]
    [Fintype K] [DecidableEq K] [Fintype C]
    (slot : ∀ g, B g → K) (inj : ∀ g, Injective (slot g))
    (v : ∀ g, B g → X) (bad : ∃ g i, v g i ≠ 0)
    (a : C → R) (units : ∀ u w, u ≠ w → IsUnit (a u - a w))
    (ok : Finset (K → C))
    (test : ∀ t ∈ ok, ∀ g, response (a ∘ t ∘ slot g) (v g) = 0) :
    ok.card * Fintype.card C ≤ Fintype.card (K → C) := by
  obtain ⟨g, i, hi⟩ := bad
  let w : K → X := extend (slot g) (v g) 0
  have eq (j) : w (slot g j) = v g j := (inj g).extend_apply _ _ j
  have ne : w ≠ 0 := fun h => hi ((eq i).symm.trans (congrFun h (slot g i)))
  apply collision_count a units ne ok
  intro t ht
  have reindex : response (a ∘ t ∘ slot g) (v g) = response (a ∘ t) w := by
    refine Fintype.sum_of_injective (slot g) (inj g) _ _ ?_ ?_
    · intro k hk
      simp only [w, extend_apply' _ _ k hk, Pi.zero_apply, smul_zero]
    · intro j
      rw [eq]
      rfl
  rw [← reindex, test t ht g]
  simp [response]

end Akita.Fold
