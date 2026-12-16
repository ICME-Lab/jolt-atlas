import Akita.UnitColumns
import Akita.MeanPatterns

/-! I0498. Quantify freedom inside the exact zero plateau. -/
namespace Akita.PlateauRepair
open Finset
variable {T B L g G : ℕ}

def legal (B T g d : ℕ) : Prop :=
  d ≤ g ∧ g-d < B ∧ (d=0 ∨ T ≤ g-d)

/--
id: F3376
from: [I0498, F2309, F2310, F2903, E03533]
keywords: [exponential plateau, attained maximum, displaced address, exact tie]

Any legal choice preserves the label and all ties.
-/
theorem preserve (e : ℕ → ℕ) (pos : 0 < T) (zero : ∀ k, T ≤ k → e k=0)
    {d : ℕ} (ok : legal B T g d) :
    e (g-d)=e g ∧ (g-d=0 ↔ g=0) ∧ (d≠0 → e (g-d)=0) := by
  obtain ⟨h,_,c⟩ := ok
  rcases c with rfl|c
  · simp
  · rw [zero _ c,zero g (by omega)]
    omega

/--
id: F3377
from: [I0498, F2309, F2904, F3376, E03535, E03536]
keywords: [two shifts, common alphabet, shortest offset, exact image]

When the envelope reaches the table end, both extremes force
the lower and upper constraints on a single positive shift.
-/
theorem window (pos : 0 < L) (large : B ≤ G) :
    (∀ k ≤ G, legal B T k 0 ∨ legal B T k L) ↔
      T+L ≤ B ∧ G < B+L := by
  unfold legal
  constructor
  · intro h
    have a := h B large
    have b := h G (le_refl _)
    omega
  · intro h k cap
    omega

/--
id: F3378
from: [I0498, F3377, E03535]
keywords: [minimum width, one displacement, gap bound, threshold]

Minimize the width before padding a common histogram.
-/
theorem width (large : B ≤ G) :
    (∃ d > 0, ∀ k ≤ G, legal B T k 0 ∨ legal B T k d) ↔
      G+T < 2*B := by
  constructor
  · rintro ⟨d,pos,h⟩
    have u := (window pos large).mp h
    omega
  · intro h
    exact ⟨G-B+1,by omega,(window (by omega) large).mpr (by omega)⟩

/--
id: F3379
from: [I0498, F3362, F3377, E03536]
keywords: [overlapping shifts, prior commitment, optional address, free position]

A smaller admissible common step retains every valid bit assignment
on the fixed envelope. Only the upper envelope matters at the right.
-/
theorem monotone {d : ℕ} (small : 0 < L) (le : L ≤ d) (top : G < B+L)
    (bound : g ≤ G) (a : legal B T g d) : legal B T g L := by
  unfold legal at *
  omega

/--
id: F3380
from: [I0498, F3363, F3376, F3379, E03536]
keywords: [shared correction, variable thresholds, group intersection, overflow]

Take an address achieving the group peak. The smallest positive
step forced there suffices exactly when a uniform shift exists.
-/
theorem group {I : Type*} (s : Finset I) (h t : I → ℕ) (i : I) (mem : i ∈ s)
    (peak : ∀ j ∈ s, h j ≤ h i) (over : B ≤ h i) :
    (∃ d, ∀ j ∈ s, legal B (t j) (h j) d) ↔
      ∀ j ∈ s, t j + (h i - B + 1) ≤ h j := by
  constructor
  · rintro ⟨d,ok⟩ j hj
    have a := ok i mem
    have b := ok j hj
    unfold legal at a b
    omega
  · intro good
    refine ⟨h i-B+1,?_⟩
    intro j hj
    have a := good j hj
    have b := peak j hj
    unfold legal
    omega

/--
id: F3381
from: [I0498, F3363, F3377, E03533, E03536]
keywords: [shared selector, overflow position, heterogeneous unit, forbidden shift]

A bank entry with one bit per key may serve all assigned query
rows if no overflow shares a key with a forbidden displacement.
-/
theorem bank {I J : Type*} (h t : I → J → ℕ) (pos : 0 < L)
    (room : ∀ i j, t i j + L ≤ B) (top : ∀ i j, h i j < B+L) :
    (∃ b : J → Bool, ∀ i j, legal B (t i j) (h i j) (if b j then L else 0)) ↔
      ∀ i k j, B ≤ h i j → t k j + L ≤ h k j := by
  have char (i : I) (j : J) (bit : Bool) :
      legal B (t i j) (h i j) (if bit then L else 0) ↔
        (B ≤ h i j → bit=true) ∧ (h i j < t i j + L → bit=false) := by
    have a := room i j
    have b := top i j
    unfold legal
    cases bit <;> simp
    omega
  simp_rw [char]
  rw [MeanPatterns.compatible]
  simp only [not_lt]

end Akita.PlateauRepair
