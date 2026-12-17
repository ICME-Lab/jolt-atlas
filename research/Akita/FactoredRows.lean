import Akita.TwoOwners
import Akita.ProjectedBin

/-! I0613. Independent axes replace dense tags. The shifted terminal
remains a linear read of two columns for each head. -/
namespace Akita.FactoredRows
open Finset Suffix ChallengeRuns TwoOwners
noncomputable section
section Tests
variable {F : Type} [Field F] [Fintype F] [DecidableEq F] {n m l a b : ℕ}

/--
id: F4166
from: [I0613, F1520, F4034, F4035, F4036, E04356]
keywords: [joint projection, common mass, disjoint variables, rank one, security work]

The two mass errors occupy distinct columns of a single matrix.
Their row and column tags must be disjoint from the update tags.
-/
theorem joint (e : Fin l → Fin n → Fin m → F) (u : Fin a → Fin b → F)
    (bad : (∃ h i j, e h i j ≠ 0) ∨ (∃ i j, u i j ≠ 0)) :
    protectedAt 3 (fun x : ((V F m × V F n) × V F l) × (V F b × V F a) =>
      tensor e x.1 + matrix u x.2) := by
  refine ChallengeRuns.disjoint (a:=3) (b:=2) (tensor e) (matrix u) ?_
  rcases bad with ⟨h,i,j,c⟩|⟨i,j,c⟩
  · exact Or.inl (threeAxes e h i j c)
  · exact Or.inr (twoAxes u i j c)

/--
id: F4167
from: [I0613, F4034, F4164]
keywords: [shifted residual, projected energy, causal term, moment tag]

At the moment draw the outstanding share has already been bound.
It may carry a fixed nonzero discrepancy even if all tested rows agree.
-/
theorem shifted (e : Fin n → Fin m → F) (z : F)
    (bad : z ≠ 0 ∨ ∃ i j, e i j ≠ 0) (s : Finset (V F m × V F n))
    (hit : ∀ x ∈ s, z + matrix e x = 0) : Suffix.bound (Q F) 2 s := by
  by_cases h : ∃ i j, e i j ≠ 0
  · obtain ⟨i,j,d⟩ := h
    exact twoAxes e i j d z s hit
  have zero : ∀ i j, e i j = 0 := by simpa using h
  have ne := bad.resolve_right h
  have emp : s = ∅ := by
    apply eq_empty_of_forall_notMem
    intro x hx
    exact ne (by simpa [matrix,AffineBatch.form,zero] using hit x hx)
  subst s
  simp [Suffix.bound]

end Tests

variable {F : Type*} [CommRing F] {I J : Type*} [Fintype I] [Fintype J]

/--
id: F4168
from: [I0613, F4165, E04356]
keywords: [reflected triangle, shift, rank one, diagonal, packed trace]

One piece has the same time factor at all its heads. Its two shift
reads and the common bias can be contracted separately.
-/
theorem shift (q : I → F) (s : J → F) (lo hi : I → J → F) (B d : F) :
    (∑ i, ∑ j, q i*s j*(lo i j+B*hi i j+d)) =
    (∑ i, q i*(∑ j, (s j*lo i j+(B*s j)*hi i j)))+
      d*(∑ i, q i)*(∑ j, s j) := by
  rw [show d*(∑ i, q i) = ∑ i, d*q i by rw [mul_sum], sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/--
id: F4169
from: [I0613, F4165, F4166]
keywords: [rank one, packed slacks, diagonal mass, weighted projection]

Both mass slacks are read with a common time vector and signed
column coefficients. The public constant term also separates.
-/
theorem mass (q : I → F) (s t : J → F) (u v : I → J → F) (eta M : F) :
    (∑ i, ∑ j, eta*(q i*s j*(M-u i j)+q i*t j*(M+1+v i j))) =
    (∑ i, q i*(∑ j, (-(eta*s j)*u i j+eta*t j*v i j))) +
      (∑ i, q i)*(∑ j, eta*(s j*M+t j*(M+1))) := by
  rw [sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

end
end Akita.FactoredRows
