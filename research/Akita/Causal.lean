import Akita.RoundTie
import Mathlib.Tactic.IntervalCases

/-! A layer sees the entire causal prefix, with arbitrary position-dependent
computations. No assumption is made about how its KV state is stored. -/

namespace Akita.Causal
open RoundTie
variable {X Y : Type*}

abbrev Layer (X : Type*) := (i : ℕ) → (Fin (i+1) → X) → X

def forward (step : ℕ → Layer X) (input : ℕ → X) : ℕ → ℕ → X
  | 0, i => input i
  | n+1, i => step n i (fun j => forward step input n j.val)

/--
id: F0186
from: [I0084]
keywords: [causal inference, greedy decoding, prefix invariance]

A causal stack at row i depends only on the first i+1 inputs.
The number of layers and the per-layer operation are arbitrary.
-/
theorem prefix_eq (step : ℕ → Layer X) (x y : ℕ → X) (n i : ℕ)
    (h : ∀ k ≤ i, x k = y k) : forward step x n i = forward step y n i := by
  induction n generalizing i with
  | zero => exact h i le_rfl
  | succ n ih =>
    simp only [forward]
    congr 1
    funext j
    exact ih j.val (fun k hk => h k (by omega))

/--
id: F0187
from: [I0084, F0186]
keywords: [causal inference, greedy decoding, batch replay, teacher forcing]

Force every token of a continuation to match its own preceding row.
A placeholder at the predicted token or anywhere later is immaterial.
-/
theorem replay (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y) (ids : ℕ → Y)
    (blank : Y) (n p r : ℕ) (hp : 0 < p) :
    (∀ j < r, pick (forward step (fun k => embed (if k < p+j then ids k else blank))
       n (p+j-1)) = ids (p+j)) ↔
    (∀ j < r, pick (forward step (fun k => embed (ids k)) n (p+j-1)) = ids (p+j)) := by
  refine forall_congr' fun j => forall_congr' fun _ => ?_
  rw [prefix_eq step (fun k => embed (if k < p+j then ids k else blank)) (fun k => embed (ids k)) n (p+j-1)
    (fun k hk => by simp [show k < p+j by omega])]

/--
id: F0188
from: [I0084, F0187]
keywords: [causal inference, greedy decoding, last-row counterexample]

A last-row test alone has a counterexample even when the
generation function is deterministic and the prompt is fixed.
-/
theorem last_insufficient :
    ∃ y : ℕ → ℕ, y 0 = 1 ∧ y 2 = y 1 + 1 ∧ y 1 ≠ y 0 + 1 := by
  exact ⟨fun k => if k = 0 then 1 else k+5, by decide⟩

def logit (a : ℤ) := (a + 512) / 1024
def gap (y a : ℤ) (i w : ℕ) := 1024*y + 511 - (if i < w then 1024 else 0) - a

/--
id: F0189
from: [I0085, F0160]
keywords: [causal inference, greedy decoding, token ID tie-breaking]

Strict comparison is required exactly for smaller vocabulary IDs.
-/
theorem threshold (y a : ℤ) (i w : ℕ) :
    0 ≤ gap y a i w ↔ logit a ≤ y ∧ (i < w → logit a < y) := by
  unfold gap logit
  split <;> omega

/--
id: F0190
from: [I0085, F0189]
keywords: [causal inference, greedy decoding, winner gap]

Checking one short gap at the winner prevents an inflated score.
Every other candidate needs just the nonnegative gap.
-/
theorem greedy (a : ℕ → ℤ) (n w : ℕ) (hw : w < n) (y : ℤ) :
    ((∀ i < n, 0 ≤ gap y (a i) i w) ∧ gap y (a w) w w < 1024) ↔
    (y = logit (a w) ∧ (∀ i < n, logit (a i) ≤ y) ∧ (∀ i < w, logit (a i) < y)) := by
  simp only [threshold]
  have e : gap y (a w) w w < 1024 ↔ y ≤ logit (a w) := by
    simp only [gap, lt_self_iff_false, if_false, logit]
    omega
  rw [e]
  constructor
  · rintro ⟨good,le⟩
    exact ⟨le_antisymm le (good w hw).1, fun i hi => (good i hi).1,
      fun i hi => (good i (by omega)).2 hi⟩
  · rintro ⟨rfl,le,lt⟩
    exact ⟨fun i hi => ⟨le i hi, lt i⟩,le_rfl⟩

/--
id: F0191
from: [I0085, F0190]
keywords: [causal inference, greedy decoding, rounded score tie]

A tie broken at the raw dot instead of the rounded score can
select the wrong token, even for two legal small integers.
-/
theorem tie :
    (0:ℤ) < 511 ∧ logit 0 = logit 511 ∧ gap (logit 511) 0 0 1 < 0 := by decide

/--
id: F0192
from: [I0085, F0190]
keywords: [causal inference, greedy decoding, inflated score]

Without anchoring the chosen score, all gap lower bounds can
hold for a losing token.
-/
theorem inflated :
    let a : ℕ → ℤ := fun i => if i = 0 then 1024 else 0
    (∀ i < 2, 0 ≤ gap 2 (a i) i 1) ∧ logit (a 1) < logit (a 0) := by
  dsimp
  exact ⟨fun i hi => by interval_cases i <;> decide,by decide⟩

end Akita.Causal
