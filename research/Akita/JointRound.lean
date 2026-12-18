import Akita.WeightedRound
import Akita.Reciprocals

/-! I0716. Count the fresh evaluation after a joint reply. -/
namespace Akita.JointRound
open Finset Suffix WeightedRound Polynomial
noncomputable section
variable {F I U : Type} [Field F] [Fintype F] [DecidableEq F]
variable [Fintype I] [DecidableEq I] [Fintype U] [DecidableEq U]

def curve (a b c t : F) := update 0 a (b-a) c t
def test (a b c : F) (d : U → F) (t : F) (v : U → F) :=
  curve a b c t+AffineBatch.form d v=0

omit [Fintype F] in
/--
id: F5358
from: [I0154, I0716, F0733, F0738, E05119, E05128]
keywords: [endpoint witness, arbitrary curvature, quadratic zeros, binary round]

One endpoint is wrong. Use the weighted-round theorem with the
corresponding Boolean selector and the zero polynomial.
-/
theorem rootsAt (a b c : F) (bad : a≠0 ∨ b≠0) (s : Finset F)
    (ok : ∀ t ∈ s, curve a b c t=0) : s.card≤2 := by
  rcases bad with h|h
  · apply WeightedRound.roots 0 a (b-a) c 0 (by simp) (by simpa) s
    simpa only [curve,eval_zero] using ok
  · apply WeightedRound.roots 1 b (b-a) c 0 (by simp) (by simpa) s
    intro t ht
    rw [eval_zero,← ok t ht]
    unfold curve WeightedRound.update
    ring

/--
id: F5359
from: [I0504, I0716, F0534, F0945, E05128]
keywords: [wrong reply, adaptive offset, independent coefficients, fresh linear test]

Any nonzero response discrepancy leaves at most one field unit,
even with arbitrary endpoint errors and curvature.
-/
theorem answer (a b c : F) (d : U → F) (wrong : ∃ u, d u≠0)
    (s : Finset (F × (U → F))) (ok : ∀ x ∈ s, test a b c d x.1 x.2) :
    bound (Q F) 1 s := by
  obtain ⟨u,h⟩ := wrong
  apply Suffix.join s ∅ (Q F) 0 1 (by simp [bound])
  intro t _
  apply Reciprocals.affine (curve a b c t) d u h
  exact fun v hv => ok (t,v) (mem_filter.mp hv).2

/--
id: F5360
from: [I0154, I0504, I0716, F5358, F5359, E05128]
keywords: [wrong endpoint, shared random evaluation, conditional alternatives]

If an endpoint is wrong, the same bound of two field units covers
both accurate and inaccurate responses.
-/
theorem endpoint (a b c : F) (d : U → F) (wrong : a≠0 ∨ b≠0)
    (s : Finset (F × (U → F))) (ok : ∀ x ∈ s, test a b c d x.1 x.2) :
    bound (Q F) 2 s := by
  by_cases e : ∃ u, d u≠0
  · exact (answer a b c d e s ok).trans (Nat.mul_le_mul_right _ (by decide : 1≤2))
  push Not at e
  have dz : d=0 := funext e
  let z := univ.filter fun t => curve a b c t=0
  have bnd := rootsAt a b c wrong z fun _ ht => (mem_filter.mp ht).2
  have sub : s ⊆ z ×ˢ (univ : Finset (U → F)) := by
    intro x h
    have eq := ok x h
    simp [test,dz,AffineBatch.form] at eq
    exact mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _,eq⟩,mem_univ _⟩
  have le := card_le_card sub
  rw [card_product,card_univ] at le
  unfold bound Q
  rw [Fintype.card_prod,← mul_assoc,mul_comm 2,mul_assoc,mul_comm (Fintype.card F)]
  exact Nat.mul_le_mul_right _ (le.trans (Nat.mul_le_mul_right _ bnd))

omit [DecidableEq F] in
/--
id: F5361
from: [I0716, F0945, E05128]
keywords: [endpoint projection, shared row weights, kernel, linear cancellation]

Hiding two fixed endpoint vectors takes at most one field unit if
either vector is nonzero. The row weights may be shared.
-/
theorem rows (a b : I → F) (bad : ∃ i, a i≠0 ∨ b i≠0) (s : Finset (I → F))
    (ok : ∀ w ∈ s, AffineBatch.form a w=0 ∧ AffineBatch.form b w=0) :
    bound (Q F) 1 s := by
  obtain ⟨i,h|h⟩ := bad
  · exact Reciprocals.affine 0 a i h s fun w hw => (zero_add _).trans (ok w hw).1
  · exact Reciprocals.affine 0 b i h s fun w hw => (zero_add _).trans (ok w hw).2

end
end Akita.JointRound
