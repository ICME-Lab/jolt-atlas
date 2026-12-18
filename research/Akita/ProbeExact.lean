import Akita.ProbePrice
import Akita.ProbeKeys

/-! I0702. Tight prices for arbitrary scalar functions at the
two restrictions. Upper bounds also apply to characteristic two. -/
namespace Akita.ProbeExact
open AffineProbes ProbeIntegral ProbeUpper ProbeKeys ProbePrice ProbeForms
open ProbeSlices (covers)
open SharedDivisor (low)

variable {n : ℕ} {D : Fin n → ℤ → ℤ} {p : Fin n → ℤ} {f g : ℤ → ℤ}

/--
id: F5095
from: [I0702, F5069, F5084, F5087, E04990]
keywords: [axis restriction, field independent dictionary, integral samples]

The chosen plans for the rational field also work over any
target field even when the direct cancellation fails.
-/
theorem extend (K : Type) [Field K] (s : Samples 65536 D p)
    (h : covers (table ℚ D) f g) : covers (table K D) f g := by
  intro m a b ok
  obtain ⟨r,e,x,y⟩ := h m a b ok
  exact ⟨r,e,transfer K s x,transfer K s y⟩

/--
id: F5096
from: [I0702, F5075, F5084, F5090, F5091, F5095, E04991]
keywords: [affine price, separate dictionaries, joint dictionary, upper bound]

Exhibit the actual dictionaries in the predicate of the lower
bound, without any restriction on the field.
-/
theorem available (K : Type) [Field K] :
    covers (table K U) id (fun _ => 0) ∧ covers (table K W) (fun _ => 0) id ∧
    covers (table K UW) id (fun _ => 0) ∧ covers (table K UW) (fun _ => 0) id := by
  have x {S : Type} [Fintype S] {T : S → ℤ → ℚ} (a : First T id) : covers T id (fun _ => 0) :=
    family (by norm_num) a ⟨fixed _,fun _ _ => fixed _,fixed _,fixed _,fixed _⟩
      (fun _ h => ⟨h,by unfold low; decide⟩)
  have y {S : Type} [Fintype S] {T : S → ℤ → ℚ} (a : Second T id) : covers T (fun _ => 0) id :=
    family (by norm_num) ⟨fixed _,fun _ _ => fixed _⟩ a (fun _ h => ⟨by unfold low; decide,h⟩)
  obtain ⟨u,w,i,j⟩ := roles ℚ
  obtain ⟨s,t,v⟩ := samples
  exact ⟨extend K s (x u),extend K t (y w),extend K v (x i),extend K v (y j)⟩

/--
id: F5097
from: [I0310, I0569, I0701, I0702, F5072, F5073, F5074, F5096, E04987, E04991]
keywords: [minimal affine size, arbitrary scalar functions, exact price, field characteristic]

The three least sizes, with a free constant and address, hold
even if different allowed plans are chosen on the two axes.
-/
theorem price (K : Type) [Field K] (two : (2:K)≠0) :
    IsLeast {n : ℕ | ∃ T : Fin n → ℤ → K, covers T id (fun _ => 0)} 4 ∧
    IsLeast {n : ℕ | ∃ T : Fin n → ℤ → K, covers T (fun _ => 0) id} 5 ∧
    IsLeast {n : ℕ | ∃ T : Fin n → ℤ → K,
      covers T id (fun _ => 0) ∧ covers T (fun _ => 0) id} 8 := by
  obtain ⟨u,w,i,j⟩ := available K
  refine ⟨⟨⟨_,u⟩,?_⟩,⟨⟨_,w⟩,?_⟩,⟨⟨_,i,j⟩,?_⟩⟩
  · rintro k ⟨T,h⟩
    simpa using four two h
  · rintro k ⟨T,h⟩
    simpa using five two h
  · rintro k ⟨T,h,g⟩
    simpa using eight two h g

end Akita.ProbeExact
