import Akita.CommonMass

/-! I0742. Any certified failed search point can shrink the
working set for finding the two adjacent sums. -/
namespace Akita.FailingShift
open Finset
variable {ι : Type*}

def score (s : Finset ι) (d : ι → ℤ) (e : ℤ → ℤ) (x : ℤ) := ∑ i ∈ s, e (x+d i)

/--
id: F5543
from: [I0742, E05295]
keywords: [nonincreasing sequence, zero threshold, filtered sum, causal mask]

A superset of the support at the lower bracket suffices for all
later exact queries to a nonnegative nonincreasing table.
-/
theorem prune (s t : Finset ι) (d : ι → ℤ) (e : ℤ → ℤ)
    (mono : Antitone e) (pos : ∀ a, 0 ≤ e a) (lo : ℤ)
    (sub : t ⊆ s) (keep : ∀ i ∈ s, 0 < e (lo+d i) → i ∈ t)
    (x : ℤ) (le : lo ≤ x) : score t d e x = score s d e x := by
  refine sum_subset sub fun i hi miss => ?_
  have := mono (add_le_add_left le (d i))
  have n := pos (x+d i)
  have z := mt (keep i hi) miss
  omega

/--
id: F5544
from: [I0742, F2957, F5543]
keywords: [failed trial, lower bracket, predecessor, threshold search]

The full and filtered tests give the same first passing shift,
including the predecessor total. No estimate accuracy is required.
-/
theorem recover (s t : Finset ι) (d : ι → ℤ) (e : ℤ → ℤ) (m lo x y : ℤ)
    (mono : Antitone e) (pos : ∀ a, 0 ≤ e a)
    (sub : t ⊆ s) (keep : ∀ i ∈ s, 0 < e (lo+d i) → i ∈ t)
    (fail : m < score s d e lo)
    (ref : score s d e x ≤ m ∧ m < score s d e (x-1))
    (trial : score t d e y ≤ m ∧ m < score t d e (y-1)) :
    lo < x ∧ x = y ∧ score t d e y = score s d e y ∧
    score t d e (y-1) = score s d e (y-1) := by
  have ant (u : Finset ι) : Antitone (score u d e) := by
    intro i j le
    exact sum_le_sum fun k _ => mono (add_le_add_left le (d k))
  have same := prune s t d e mono pos lo sub keep
  have lower : lo < y := by
    by_contra! rev
    exact (not_lt_of_ge ((same lo le_rfl) ▸ (ant t rev).trans trial.1)) fail
  have h := same y lower.le
  have g := same (y-1) (by omega)
  have eq := CommonMass.first _ (ant s) m x y ref (by rwa [← h, ← g])
  exact ⟨eq ▸ lower, eq, h, g⟩

/--
id: F5545
from: [I0742, E05295]
keywords: [warp reduction, integer sum, sentinel, 16K]

All partial sums including the sentinel fit in a signed 32-bit word.
-/
theorem capacity (s : Finset ι) (a : ι → ℕ) (n : s.card ≤ 16384)
    (bound : ∀ i ∈ s, a i ≤ 32769) : ∑ i ∈ s, a i < 2^31 := by
  have h := sum_le_sum bound
  rw [sum_const,smul_eq_mul] at h
  omega

end Akita.FailingShift
