import Akita.PowerTags

/-! I0711. Write the three reflected monomials as the coefficients
of one product per cell. No division at an evaluation point. -/
namespace Akita.TernaryProduct
open MvPolynomial Finset SignedCount SignedMirror ScoreCone ScoreWeights PairOrient
noncomputable section
variable (F : Type*) [Field F] {I : Type*} {n : ℕ}

def factor (w : Word n) (k : Fin 3) : MvPolynomial (Fin n) F :=
  ∏ i, if w i=k then X i else 1

def exps (w : Word n) : Fin n → ℕ := fun i => (w i).val
def centre (n : ℕ) := PowerTags.tag F (exps (middle n))
def left (w : Word n) := factor F w 1 * factor F w 2 * (factor F w 2 + factor F w 0)
def right (w : Word n) := -factor F w 1 * (factor F w 2 + factor F w 0)^2

/--
id: F5255
from: [I0711, F5224, F5247, F5251, E05052]
keywords: [three monomials, common product, ternary factorization, opposite endpoint]

Sorting variables by ternary symbol gives the centre, the endpoint
and the complementary endpoint, including at zero coordinates.
-/
theorem three (w : Word n) :
    factor F w 1 * factor F w 2 * factor F w 0=centre F n ∧
    factor F w 1 * (factor F w 2)^2=PowerTags.tag F (exps w) ∧
    factor F w 1 * (factor F w 0)^2=PowerTags.tag F (exps (reverseWord w)) := by
  unfold factor centre PowerTags.tag exps middle reverseWord
  refine ⟨?_,?_,?_⟩ <;>
    simp only [pow_two,← prod_mul_distrib] <;>
    refine prod_congr rfl fun i _ => ?_ <;>
    generalize w i=k <;>
    fin_cases k <;> simp +decide [turn,pow_two]

/--
id: F5256
from: [I0711, F5224, F5255, E05052]
keywords: [single product, ternary gain weights, monomial endpoints]

The two score coefficients give one product and exactly the desired tags.
-/
theorem output (w : Word n) :
    factors (left F w) (right F w) (centre F n) ∧
    plus (left F w) (centre F n)=PowerTags.tag F (exps w) ∧
    minus (left F w) (right F w) (centre F n)=PowerTags.tag F (exps (reverseWord w)) := by
  have h := produce (factor F w 2) (factor F w 0) (factor F w 1)
  rw [(three F w).1,(three F w).2.1,(three F w).2.2] at h
  exact h

/--
id: F5257
from: [I0711, F5236, F5250, F5256, E05052]
keywords: [paired slots, monomial identification, coefficient basis]

All of the slots are monomials with the assigned exponent vectors.
-/
theorem tags (p : I → Word n) :
    slot (left F ∘ p) (right F ∘ p) (centre F n)=
      fun t => PowerTags.tag F (exps (assign (middle n) reverseWord p t)) := by
  funext t
  rcases t with _|⟨i,_|_⟩
  · rfl
  · exact (output F (p i)).2.1
  · exact (output F (p i)).2.2

/--
id: F5258
from: [I0711, F5238, F5241, F5250, F5252, F5254, F5256, F5257, E05067, E05068]
keywords: [paired scores, single product, coefficient independence, degree budget]

Any distinct paired ternary labels of bounded weight give a valid
separating product with that total degree bound.
-/
theorem assemble [Fintype I] (p : I → Word n) (d : ℕ)
    (inj : Function.Injective (assign (middle n) reverseWord p))
    (small : ∀ t, weight (assign (middle n) reverseWord p t)≤d) :
    ScoreLimit.single (left F ∘ p) (right F ∘ p) (centre F n) d := by
  have hi : Function.Injective (@exps n) :=
    fun _ _ h => funext fun i => Fin.ext (congrFun h i)
  refine ⟨?_,fun i => (output F (p i)).1,?_⟩
  · rw [criterion,tags]
    exact PowerTags.separate F _ (hi.comp inj)
  · rw [ScoreLimit.slots,tags]
    intro t
    rw [PowerTags.degree]
    exact small t

end
end Akita.TernaryProduct
