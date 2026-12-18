import Akita.JointRound

/-! I0716. One conditional count for simultaneous comparisons and replies. -/
namespace Akita.JointCount
open Finset Suffix JointRound
noncomputable section
variable {A B F I U : Type}

/--
id: F5362
from: [I0716, F0534, E05128]
keywords: [cardinality rescaling, fixed denominator, conditional cost]

Rescale a counting bound to a common denominator.
-/
theorem rescale [Fintype A] (s : Finset A) (q d k : ℕ) (h : bound q d s) :
    bound (q*k) (d*k) s := by
  unfold bound at *
  rw [← mul_assoc,mul_right_comm d]
  exact Nat.mul_le_mul_right _ h

/--
id: F5363
from: [I0716, F0534, E05128]
keywords: [independent product, first draw, extra randomness]

Unused independent coordinates do not change a bound.
-/
theorem independent [Fintype A] [Fintype B] (s : Finset A) (q d : ℕ) (h : bound q d s) :
    bound q d (s ×ˢ (univ : Finset B)) ∧ bound q d ((univ : Finset B) ×ˢ s) := by
  unfold bound at *
  rw [card_product,card_product,card_univ,Fintype.card_prod,Fintype.card_prod]
  constructor <;> convert Nat.mul_le_mul_right (Fintype.card B) h using 1 <;> ring

abbrev Early (F I A : Type) := (I → F) × A
abbrev Draw (F I A U : Type) := Early F I A × F × (U → F)

variable [Field F] [Fintype F] [DecidableEq F] [Fintype I] [DecidableEq I]
variable [Fintype A] [DecidableEq A] [Fintype U] [DecidableEq U]

def passed (a b : I → F) (c : Early F I A → F) (d : Early F I A → U → F)
    (z : Draw F I A U) :=
  test (AffineBatch.form a z.1.1) (AffineBatch.form b z.1.1) (c z.1) (d z.1) z.2.1 z.2.2

/--
id: F5364
from: [I0716, F0534, F5360, F5361, F5363, E05128]
keywords: [first draw, gain error, adaptive curvature, two-stage count]

A fixed wrong gain costs at most three field units. Both replies
can depend on the whole first draw, including the row weights.
-/
theorem gain (a b : I → F) (c : Early F I A → F) (d : Early F I A → U → F)
    (bad : ∃ i, a i≠0 ∨ b i≠0) (s : Finset (Draw F I A U))
    (ok : ∀ z ∈ s, passed a b c d z) : bound (Q F) 3 s := by
  let r := univ.filter fun w => AffineBatch.form a w=0 ∧ AffineBatch.form b w=0
  have e := rows a b bad r fun _ hw => (mem_filter.mp hw).2
  apply Suffix.join s _ (Q F) 1 2 (independent (B:=A) r _ _ e).1
  intro x hx
  have miss : AffineBatch.form a x.1≠0 ∨ AffineBatch.form b x.1≠0 := by
    by_contra! h
    exact hx (mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _,h⟩,mem_univ _⟩)
  apply endpoint _ _ (c x) (d x) miss
  exact fun t ht => ok (x,t) (mem_filter.mp ht).2

/--
id: F5365
from: [I0504, I0716, F0534, F5359, F5362, F5363, E05128]
keywords: [support miss, arbitrary first response, bad projection, support cost]

Outside a rare set of supports, at least one short answer must be
incorrect. The fresh evaluation adds at most one field unit.
-/
theorem support (a b : I → F) (c : Early F I A → F) (d : Early F I A → U → F)
    (m r : ℕ) (rare : Finset A) (price : bound m r rare)
    (bad : ∀ x : Early F I A, x.2 ∉ rare → ∃ u, d x u≠0) (s : Finset (Draw F I A U))
    (ok : ∀ z ∈ s, passed a b c d z) : bound (m*Q F) (r*Q F+m) s := by
  have e := (independent (B:=I → F) rare _ _ price).2
  apply Suffix.join s _ _ _ _ (rescale _ _ _ (Q F) e)
  intro x hx
  have ne : x.2 ∉ rare := fun h => hx (mem_product.mpr ⟨mem_univ _,h⟩)
  have le := answer (AffineBatch.form a x.1) (AffineBatch.form b x.1) (c x) (d x)
    (bad x ne) (sectionAt s x) fun t ht => ok (x,t) (mem_filter.mp ht).2
  rw [mul_comm m]
  simpa only [one_mul] using rescale _ _ _ m le

/--
id: F5366
from: [I0716, F5362, F5364, F5365, E05128, E05129]
keywords: [exclusive cases, maximum error, fixed data, two draws]

The complete conditional bound is the maximum of the two costs.
There is no sum over all rows, sites or support coordinates.
-/
theorem either (a b : I → F) (c : Early F I A → F) (d : Early F I A → U → F)
    (m r : ℕ) (rare : Finset A) (price : bound m r rare)
    (bad : (∃ i, a i≠0 ∨ b i≠0) ∨ (∀ x : Early F I A, x.2 ∉ rare → ∃ u, d x u≠0))
    (s : Finset (Draw F I A U)) (ok : ∀ z ∈ s, passed a b c d z) :
    bound (m*Q F) (max (3*m) (r*Q F+m)) s := by
  rcases bad with h|h
  · have g := rescale _ _ _ m (gain a b c d h s ok)
    rw [mul_comm (Q F)] at g
    exact g.trans (Nat.mul_le_mul_right _ (le_max_left _ _))
  · exact (support a b c d m r rare price h s ok).trans (Nat.mul_le_mul_right _ (le_max_right _ _))

end
end Akita.JointCount
