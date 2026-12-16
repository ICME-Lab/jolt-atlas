import Akita.MomentTail
import Akita.CommonMass

/-! I0502. Small slack at the endpoint and sparse predecessor tests. -/
namespace Akita.MassTail
open Finset MomentTail CommonMass
variable {I : Type*}

/--
id: F3394
from: [I0502, F1881, F1884, F1889, E02286, E03549]
keywords: [first passing center, triangular margin, bounded slack, zero tail]

At an entrance to the passing interval, the excess is at most
the sum of the nonnegative shifted gaps.
-/
theorem endpoint (s : Finset I) (d : I → ℤ) (c : ℤ) (size : 1 < s.card)
    (hc : 0 ≤ c) (ok : 0 < margin s d c)
    (before : c=0 ∨ margin s d (c-1) ≤ 0) :
    0 ≤ margin s d c-1 ∧ margin s d c-1 ≤ ∑ i ∈ s, d i := by
  refine ⟨by omega,?_⟩
  rcases before with rfl|prev
  · have h : 0 ≤ ∑ i ∈ s, tri (d i-0) := sum_nonneg fun i _ => pos _
    have u : 0 ≤ ∑ i ∈ s, d i := sum_nonneg (accept hc ok)
    unfold margin
    have c : tri (-1-0) = 1 := by decide
    omega
  · have h := step s d c
    have e := mul_nonneg (show 0 ≤ (s.card:ℤ)-1 by omega) hc
    omega

/--
id: F3395
from: [I0502, F1884, F1889, F1890, F3394, E02286, E03549]
keywords: [triangular test, smallest center, slack digit, coverage]

Every cover admits a center no larger than the given one,
with this upper bound on the slack.
-/
theorem shrink (s : Finset I) (d : I → ℤ) (size : 1 < s.card)
    (c : ℕ) (ok : 0 < margin s d c) :
    ∃ b : ℕ, b ≤ c ∧ 0 < margin s d b ∧
      margin s d b - 1 ≤ ∑ i ∈ s, d i := by
  classical
  have existsB : ∃ b : ℕ, 0 < margin s d b := ⟨c,ok⟩
  let b := Nat.find existsB
  have yes : 0 < margin s d b := Nat.find_spec existsB
  refine ⟨b,Nat.find_min' existsB ok,yes,(endpoint s d b size (by omega) yes ?_).2⟩
  by_cases hz : b=0
  · left
    omega
  right
  have e : ¬ 0 < margin s d ((b-1:ℕ):ℤ) :=
    Nat.find_min existsB (show b-1 < b by omega)
  rw [Nat.cast_sub (by omega : 1 ≤ b), Nat.cast_one] at e
  omega

/--
id: F3396
from: [I0502, F2957, E03548]
keywords: [partial predecessor sum, minimal shift, antitone total, lower bound]

Any checked lower bound on the neighboring column suffices to recover
the same first passing shift as a complete predecessor sum.
-/
theorem unique (f : ℤ → ℤ) (hf : Antitone f) (A i j L : ℤ)
    (z : f i ≤ A) (strict : A < L) (lower : L ≤ f (i-1))
    (target : f j ≤ A ∧ A < f (j-1)) : i=j :=
  first f hf A i j ⟨z,lt_of_lt_of_le strict lower⟩ target

/--
id: F3397
from: [I0502, F2958, F2959, F3396, E03548]
keywords: [one interpolation unit, anchor, diagonal residual, exact weights]

At K=1 the witness of strict excess never changes either coefficient.
-/
theorem anchor (A Z Y : ℤ) (z : Z ≤ A) (y : A < Y) :
    portion 1 A Z Y = 0 ∧ left 1 A Z Y = A-Z := by
  obtain ⟨u,v,_,_,e⟩ := split 1 A Z Y (by decide) z y
  have h : portion 1 A Z Y = 0 := by omega
  rw [h] at e
  exact ⟨h,by linarith⟩

/--
id: F3398
from: [I0502, F3396, E03548, E03550]
keywords: [boundary predecessor, minimum restored sites, mass test, exact count]

Each omitted boundary position supplies precisely one extra unit.
-/
theorem boundary (A Y n : ℤ) (room : 0 ≤ n) :
    A < Y+n ↔ max 0 (A+1-Y) ≤ n := by omega

end Akita.MassTail
