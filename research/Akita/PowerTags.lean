import Akita.SignedMirror

/-! I0711. Distinct exponent vectors label independent channels. -/
namespace Akita.PowerTags
open MvPolynomial Finset
noncomputable section
variable (F : Type*) [Field F] {σ T : Type*} [Fintype σ]

def tag (w : σ → ℕ) : MvPolynomial σ F := ∏ i, (X i)^(w i)

/--
id: F5251
from: [I0282, I0711, F1918, F3152, E05067]
keywords: [monomial labels, finite exponent indexing, coordinate product]

A product of powers over the full set of variables has the prescribed
exponent vector, including zero entries.
-/
theorem power (w : σ → ℕ) :
    tag F w=monomial (Finsupp.equivFunOnFinite.symm w) 1 := by
  rw [monic_monomial_eq,Finsupp.prod_fintype _ _ (fun _ => pow_zero _)]
  rfl

/--
id: F5252
from: [I0711, F5249, F5251, E05067]
keywords: [total degree, exponent weight, monomial tag]

A tag has degree equal to its weight.
-/
theorem degree (w : σ → ℕ) : (tag F w).totalDegree=∑ i, w i := by
  rw [power,totalDegree_monomial _ one_ne_zero,Finsupp.sum_fintype _ _ (fun _ => rfl)]
  rfl

/--
id: F5253
from: [I0711, F3152, F5238, F5251, E05067]
keywords: [coefficient extraction, monomial independence, exponent injection]

Reading the coefficient of the selected monomial recovers its scalar.
-/
theorem recover [Fintype T] (w : T → σ → ℕ) (inj : Function.Injective w)
    (r : T → F) (t : T) :
    coeff (Finsupp.equivFunOnFinite.symm (w t)) (∑ i, C (r i)*tag F (w i))=r t := by
  classical
  simp only [coeff_sum,coeff_C_mul,power,coeff_monomial,Equiv.apply_eq_iff_eq,
    inj.eq_iff]
  simp

/--
id: F5254
from: [I0711, F5238, F5253, E05067]
keywords: [independent labels, monomial separation, distinct powers]

Distinct exponent vectors separate arbitrary fixed errors.
-/
theorem separate [Fintype T] (w : T → σ → ℕ) (inj : Function.Injective w) :
    ScoreWeights.free (fun t => tag F (w t)) := by
  intro r h t
  have e := recover F w inj r t
  rw [h,coeff_zero] at e
  exact e.symm

end
end Akita.PowerTags
