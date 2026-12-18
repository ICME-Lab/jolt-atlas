import Akita.CeilingEnergy
import Akita.PooledLift

/-! I0706. Pool the upper comparison across unrelated rows.
The row scales, plans and charge allowances may all differ. -/
namespace Akita.CeilingGuard
open Finset RatioDirection RatioBracket TernaryCell TernaryRow CeilingEnergy
open RoundTie (P)
open SharedDivisor (low)
variable {I : Type*}

def group (s : Finset I) (t : I → ℤ) :=
  s.card≤8191 ∧ ∑ i ∈ s, (524288+allowance (t i))<U

def pooled (s : Finset I) (t : I → ℤ) (z : I → Row) :=
  ∃ y : ℤ, low U y ∧ ((∑ i ∈ s, charge (t i) (current (z i)) : ℤ) : ZMod P)=(y : ZMod P)

/--
id: F5156
from: [I0500, I0659, I0705, I0706, F5146, F5152, F5154, F5155, E05019, E05022]
keywords: [shared guard, variable scale, pooled energy, upper score, exact lift]

A single 32-bit range suffices for the entire group of upper-score
congruences once the cells and the two-word comparison ranges hold.
-/
theorem guard (s : Finset I) (x z : I → Row) (d t v : I → ℤ)
    (batch : group s t)
    (band : ∀ i ∈ s, admissible (t i) (d i))
    (valid : ∀ i ∈ s, ∀ j, word (z i j))
    (rounds : ∀ i ∈ s, code (x i) (d i) 1=current (z i))
    (inV : ∀ i ∈ s, low W (v i))
    (eq : ∀ i ∈ s, ((-score (x i) (current (z i)) 8192 (d i) : ℤ) : ZMod P)=
      (v i : ZMod P)) :
    pooled s t z ↔ ∀ i ∈ s, -score (x i) (current (z i)) 8192 (d i)=v i := by
  let cost (i : I) := charge (t i) (current (z i))
  let exactRow (i : I) := -score (x i) (current (z i)) 8192 (d i)=v i
  have le (i : I) (hi : i ∈ s) (e : exactRow i) :
      0≤cost i ∧ cost i≤524288+allowance (t i) :=
    window _ _ _ _ _ (band i hi) (rounds i hi) (inV i hi) e
  refine PooledLift.iff_all (P:=P) s cost exactRow U (fun i hi =>
    lift _ _ _ _ _ (band i hi) (valid i hi) (rounds i hi) (inV i hi) (eq i hi))
    (fun i hi e => (le i hi e).1) ?_ (by decide) ?_
  · have rawBound (i : I) (hi : i ∈ s) : cost i≤122153046016 :=
      (raw _ _ (band i hi).2.1 (valid i hi)).2
    have total := sum_le_sum rawBound
    rw [sum_const,nsmul_eq_mul] at total
    have n := batch.1
    norm_num [P]
    omega
  · intro h
    exact (sum_le_sum fun i hi => (le i hi (h i hi)).2).trans_lt batch.2

/--
id: F5157
from: [I0695, I0705, I0706, F5154, F5156, E05019, E05022]
keywords: [uniform row bound, two words, full interval, group size]

The full interval admits 8153 rows per pair of guard words.
-/
theorem wide (s : Finset I) (d : I → ℤ) (n : s.card≤8153)
    (band : ∀ i ∈ s, 109222≤d i ∧ d i≤3340646626) :
    group s (fun _ => 2457) ∧ ∀ i ∈ s, admissible 2457 (d i) := by
  refine ⟨⟨by omega,?_⟩,?_⟩
  · rw [sum_const,nsmul_eq_mul]
    norm_num [allowance,U]
    omega
  · intro i hi
    have b := band i hi
    unfold admissible W
    omega

/--
id: F5158
from: [I0695, I0705, I0706, F5154, F5156, E05019, E05022]
keywords: [uniform row bound, no offset, large divisor, centered normalization]

Every group in the prior scale band also lies in this wider large-divisor region.
-/
theorem large (s : Finset I) (d : I → ℤ) (n : s.card≤8191)
    (band : ∀ i ∈ s, W≤d i ∧ d i≤3340646626) :
    group s (fun _ => 0) ∧ ∀ i ∈ s, admissible 0 (d i) := by
  refine ⟨⟨n,?_⟩,?_⟩
  · rw [sum_const,nsmul_eq_mul]
    norm_num [allowance,U]
    omega
  · intro i hi
    have b := band i hi
    unfold admissible
    unfold W at b ⊢
    omega

/--
id: F5159
from: [I0268, I0500, I0706, F1749, F5156, E05019]
keywords: [ordinary word, affine slack, stride, score range, pooled guard]

Both interval choices are linear images of two ordinary words, with no restricted addresses.
-/
theorem two (y : ℤ) :
    (low W y ↔ ∃ a b, word a ∧ word b ∧ y=a+4095*b) ∧
    (low U y ↔ ∃ a b, word a ∧ word b ∧ y=a+65536*b) := by
  have one (c : ℤ) (hc : 0<c ∧ c≤65536) :
      low (65536+c*65535) y ↔ ∃ a b, word a ∧ word b ∧ y=a+c*b := by
    rw [← IntervalStride.image _ _ _ _ (by decide) hc]
    constructor
    · rintro ⟨b,p,q,w⟩
      exact ⟨_,b,w,⟨p,by omega⟩,by ring⟩
    · rintro ⟨a,b,w,⟨p,q⟩,rfl⟩
      exact ⟨b,p,by omega,by simpa using w⟩
  exact ⟨one 4095 (by decide),one 65536 (by decide)⟩

end Akita.CeilingGuard
