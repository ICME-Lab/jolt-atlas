import Akita.PackedLows

/-! I0337. A single late affine histogram over all slots.
Only the selected slot has to represent the recipient's statement.
The global occurrence test must authenticate every slot's fixed data. -/
namespace Akita.SharedHistogram
open Finset DirectBins AffineLookup
noncomputable section
variable {I S J K F : Type*} [Field F] [DecidableEq S] {p : ℕ}

def key (k : S → I → F) (x : S × I) := k x.1 x.2

def dir (w : S → J → I → F) : Option (S × J) → S × I → F
  | none, _ => 1
  | some (s,j), (t,i) => if t=s then w s j i else 0

def targets (t : K → S → J → F) (guard : K → F) (l : K) : Option (S × J) → F
  | none => guard l
  | some (s,j) => t l s j

variable [Fintype S] [Fintype J]

def mix (w : S → J → I → F) (r : Option (S × J) → F) :=
  column (fun _ => 0) r (dir w)

/--
id: F2365
from: [I0337, F1964, E02583]
keywords: [disjoint union, independent recipients, affine slot, global guard]

The shared test needs only one unit term and the local directions
at each live occurrence. Other slots contribute zero there.
-/
theorem localWeight (w : S → J → I → F) (r : Option (S × J) → F) (s : S) (i : I) :
    mix w r (s,i) = r none + ∑ j, r (some (s,j))*w s j i := by
  unfold mix column DirectBins.fold
  rw [zero_add,Fintype.sum_option,Fintype.sum_prod_type]
  simp only [dir,mul_one]
  rw [sum_eq_single_of_mem s (mem_univ s)]
  · simp
  · intro t _ ne
    simp [Ne.symm ne]

omit [Fintype J] in
/--
id: F2366
from: [I0337, E02583]
keywords: [prescribed total, zero extension, slot isolation, lookup column]

Each slotted direction reads exactly the selected local functional.
-/
theorem localRead (live : Finset I) (k : S → I → F)
    (w : S → J → I → F) (f : F → F) (s : S) (j : J) :
    AffineLookup.read (univ ×ˢ live) (key k) (dir w (some (s,j))) f = AffineLookup.read live (k s) (w s j) f := by
  unfold AffineLookup.read dot
  rw [sum_product,sum_eq_single_of_mem s (mem_univ s)]
  · simp [key,dir]
  · intro t _ ne
    simp [dir,ne]

omit [DecidableEq S] in
/--
id: F2367
from: [I0337, E02582, E02583]
keywords: [common target, affine projection, slot coefficients]

One public collection of bound totals supplies the right target.
The zero intercept requires no data from another client.
-/
theorem localTarget (t : K → S → J → F) (guard : K → F) (l : K)
    (r : Option (S × J) → F) :
    DirectBins.fold r 0 (targets t guard l) = r none * guard l +
      ∑ s, ∑ j, r (some (s,j)) * t l s j := by
  simp only [DirectBins.fold,zero_add,Fintype.sum_option,Fintype.sum_prod_type,targets]

/--
id: F2368
from: [I0337, F2366, F1967, E02582, E02583]
keywords: [shared histogram, independent verifier, selected slot, affine projection, two poles]

A bad key or scalar at one specified slot suffices for the global
bound. The other slots' fixed targets and keys need no validity
assumption. Both reciprocal equalities concern the actual union.
-/
theorem risk [DecidableEq F] [Fintype F] [DecidableEq J] [CharP F p]
    (live : Finset I) (D : Finset F) (k : S → I → F) (w : S → J → I → F)
    (f : K → F → F) (t : K → S → J → F) (guard : K → F)
    (small : Fintype.card S * live.card < p) (s : S)
    (bad : (∃ i ∈ live, k s i ∉ D) ∨ ∃ l j, t l s j ≠ AffineLookup.read live (k s) (w s j) (f l))
    (c : (Option (S × J) → F) → F → F)
    (a : Finset ((Option (S × J) → F) × F × F))
    (table : ∀ z ∈ a, ∀ l, DirectBins.fold z.1 0 (targets t guard l) = dot D (c z.1) (f l))
    (poles : ∀ z ∈ a,
       ColumnLookup.passes (univ ×ˢ live) (key k) (mix w z.1) D (c z.1) z.2.1 ∧
       ColumnLookup.passes (univ ×ˢ live) (key k) (mix w z.1) D (c z.1) z.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F) (Suffix.Q F+
      (Fintype.card S * live.card+D.card-1)*(Fintype.card S * live.card+D.card-1)) a := by
  have fail : (∃ i ∈ univ ×ˢ live, key k i ∉ D) ∨ ∃ l,
      (0:F) ≠ AffineLookup.read (univ ×ˢ live) (key k) (fun _ => 0) (f l) ∨
      ∃ d, targets t guard l d ≠ AffineLookup.read (univ ×ˢ live) (key k) (dir w d) (f l) := by
    rcases bad with ⟨i,hi,h⟩ | ⟨l,j,h⟩
    · exact .inl ⟨(s,i),mem_product.mpr ⟨mem_univ _,hi⟩,h⟩
    · refine .inr ⟨l,.inr ⟨some (s,j),?_⟩⟩
      rw [localRead]
      exact h
  have size : (univ ×ˢ live : Finset (S × I)).card < p := by simpa using small
  have out := AffineLookup.risk _ D (key k) (fun _ => 0) (dir w) none
    (by intros; rfl) size f (fun _ => 0) (targets t guard) fail c a table poles
  simpa only [card_product,card_univ] using out

/--
id: F2369
from: [I0337, F2368, E02582]
keywords: [fixed prefix, local reciprocal, adjustable slot, aggregation hazard]

Checking only one local summand against an unauthenticated residual
after a pole does not enforce the global test.
-/
theorem adjustable (own want : F) : ∃ other, own+other=want :=
  ⟨want-own,by ring⟩

/--
id: F2370
from: [I0337, F2368, E02582]
keywords: [Maverick, Q10, batch size, two poles, prime64]

The alternative fixed-prefix budgets for 24 copies of two examples
remain below the same two inverse-field units. These are conditional
window sizes, independent of whether the observed traces fit.
-/
theorem prices :
    let p := 2^64-59
    let q := p^2
    let m := 24*40*1024*1025/2
    let n := 24*448*1024*1025/2
    m < p ∧ n < p ∧ q+(m+1081728-1)^2 ≤ 2*q ∧ q+(n+8560336707-1)^2 ≤ 2*q := by decide

end
end Akita.SharedHistogram
