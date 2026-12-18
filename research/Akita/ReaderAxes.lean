import Akita.FactoredRows

/-! I0729. Factor verifier work over time independently of the head labels. -/
namespace Akita.ReaderAxes
open Finset
variable {F T H C : Type*} [CommRing F] [Fintype T] [Fintype H] [Fintype C]

/--
id: F5497
from: [I0729]
keywords: [diagonal cancellation, attention, row sum, weighted column, reflected triangle]

For an arbitrary oriented matrix and a separately weighted diagonal,
the difference used in the value equation loses the entire diagonal.
The second equality gives the column required by the key equation.
-/
theorem diagonal (B : T → T → F) (u d : T → F) (a b w : F) (i : T) :
    let col := (∑ t, (w*u t)*(a*B t i)) + (w*u i)*(b*d i)
    let row := (∑ t, a*B i t) + b*d i
    col - w*u i*row =
      w*a*((∑ t, u t*B t i) - u i*(∑ t, B i t)) ∧
    col = w*a*(∑ t, u t*B t i) + w*b*(u i*d i) := by
  have hc : (∑ t, (w*u t)*(a*B t i)) = w*a*(∑ t, u t*B t i) := by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  dsimp only
  rw [hc, ← mul_sum]
  exact ⟨by ring, by ring⟩

/--
id: F5498
from: [I0729]
keywords: [mass equation, query time, two projections, diagonal, shared row]

The two projections of each shared row suffice for every head, with
independent scalar labels for the triangle and for the diagonal.
-/
theorem mass (r d q : T → F) (a b z : F) :
    (∑ i, (a*r i+b*d i)*(1+z*q i)) =
    a*((∑ i, r i)+z*(∑ i, r i*q i)) + b*((∑ i, d i)+z*(∑ i, d i*q i)) := by
  simp only [mul_add, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F5499
from: [I0729]
keywords: [rotary, phase table, verifier, shared time vector, tensor contraction]

All label-dependent channel coefficients can read one contraction
of the phase table. The table need not be trigonometric.
-/
theorem shared (p : T → C → F) (t : T → F) (k : H → C → F) (a : H → F) :
    (∑ h, a h*(∑ i, t i*(∑ c, k h c*p i c))) =
    ∑ h, a h*(∑ c, k h c*(∑ i, t i*p i c)) := by
  refine sum_congr rfl fun h _ => congrArg _ ?_
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end Akita.ReaderAxes
