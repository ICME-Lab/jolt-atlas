import Akita.MirrorSlots

/-! I0709. Two arbitrary residuals per row and one common residual. -/
namespace Akita.MirrorTest
open Finset RowCheck MirrorSlots SignProducts MvPolynomial
noncomputable section
variable {I F : Type*} [Fintype I] {n : ℕ} [Field F]

def value (a : I → Row n) (u v : I → F) (c : F) (r : Fin n → F) :=
  (∑ i, (u i*(eqWeight r (a i))^2+v i*(eqWeight r (SignProducts.flip (a i)))^2))+c*mass r

def clear (u v : I → F) (c : F) := (∀ i, u i=0 ∧ v i=0) ∧ c=0

/--
id: F5197
from: [I0359, I0709, F2484, F2486, F5196, E05045, E05046]
keywords: [complementary weights, quadratic residual, total degree, one scalar]

The old sign polynomial represents the two arbitrary channels
and an additional scalar without a separate challenge.
-/
theorem represent (a : I → Row n) (u v : I → F) (c : F) :
    (SignProducts.diff (place a u v) c).totalDegree≤2*n ∧
    ∀ r, eval r (SignProducts.diff (place a u v) c)=value a u v c r := by
  refine ⟨SignProducts.degree _ _,fun r => ?_⟩
  rw [SignProducts.evaluate,MirrorSlots.dot a u v (fun j => (eqWeight r j)^2)]
  rfl

/--
id: F5198
from: [I0359, I0709, F5195, E05045, E05046]
keywords: [paired errors, completeness, zero padding, bad coefficient]

Failure of the original joint condition supplies a nonzero
diagonal or the nonzero common scalar.
-/
theorem witness (a : I → Row n) (ha : Function.Injective (addr a)) (u v : I → F) (c : F)
    (bad : ¬clear u v c) : (∃ t, place a u v t≠0) ∨ c≠0 := by
  by_contra! h
  refine bad ⟨fun i => ?_,h.2⟩
  have e := MirrorSlots.read a ha u v i
  rw [h.1,h.1] at e
  exact ⟨e.1.symm,e.2.symm⟩

/--
id: F5199
from: [I0359, I0709, F2485, F5198, E05045, E05046]
keywords: [polynomial identity, exact separation, paired channels, aggregate constraint]

The formal polynomial vanishes exactly at the desired constraints.
-/
theorem identity (two : (2:F)≠0) (hn : 0<n)
    (a : I → Row n) (ha : Function.Injective (addr a)) (u v : I → F) (c : F) :
    SignProducts.diff (place a u v) c=0 ↔ clear u v c := by
  constructor
  · intro e
    by_contra bad
    exact SignProducts.nonzero two hn _ _ (witness a ha u v c bad) e
  · rintro ⟨z,rfl⟩
    have p : ∀ t, place a u v t=0 := by
      intro t
      simp [place,fun i => (z i).1,fun i => (z i).2]
    simp [SignProducts.diff,p]

/--
id: F5200
from: [I0359, I0709, F2487, F5196, F5198, E05045, E05046]
keywords: [finite alphabet, fixed residuals, complemented rows, polynomial zero count]

For fixed residuals, the same 2n bound as in I0359 covers both
channels and the common scalar on an arbitrary finite alphabet.
-/
theorem count [DecidableEq F] (two : (2:F)≠0) (hn : 0<n)
    (a : I → Row n) (ha : Function.Injective (addr a)) (u v : I → F) (c : F)
    (bad : ¬clear u v c) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) | value a u v c r=0} / (#S^n : ℚ≥0) ≤
    ((2*n : ℕ) : ℚ≥0) / #S := by
  have e := SignProducts.risk two hn _ _ (witness a ha u v c bad) S
  simpa only [fun r => MirrorSlots.dot a u v (fun j => (eqWeight r j)^2),value] using e

end
end Akita.MirrorTest
