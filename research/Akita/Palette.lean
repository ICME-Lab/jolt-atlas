import Akita.ForcedBudget

/-! I0712. Expand short tables of repeated coordinates. -/
namespace Akita.Palette
open Finset
variable {I J : Type} [Fintype I] [Fintype J]

def expands (w : J → ℕ) (t : I → J) :=
  ∀ (T : Type) [AddCommMonoid T] (f : J → T), (∑ i, f (t i))=∑ j, w j • f j

/--
id: F5289
from: [I0303, I0686, I0712, F2129, F4786, F5178, E05087]
keywords: [multiplicity, finite histogram, local statistics, exact realization]

A single assignment of types realizes all additive local statistics
of a histogram on a prescribed set of the required size.
-/
theorem realize (I : Type) [Fintype I] (w : J → ℕ) (size : (∑ j, w j)=Fintype.card I) :
    ∃ t : I → J, expands w t := by
  let e : I ≃ Σ j, Fin (w j) := Fintype.equivOfCardEq (by
    simp [Fintype.card_sigma,size])
  refine ⟨fun i => (e i).1,?_⟩
  intro T _ f
  calc
    _ = ∑ v : (Σ j, Fin (w j)), f v.1 := Equiv.sum_comp e (fun v => f v.1)
    _ = _ := by simp [Fintype.sum_sigma]

/--
id: F5290
from: [I0712, F5289, E05087]
keywords: [histogram realization, finite cardinality, additive test]

The sole size condition is necessary, even with just the constant
natural-valued statistic.
-/
theorem size (w : J → ℕ) (t : I → J) (ok : expands w t) :
    (∑ j, w j)=Fintype.card I := by
  simpa using (ok ℕ (fun _ => 1)).symm

end Akita.Palette
