import Akita.Q4FullRules

/-! I0823. Supply the local conditions used in the extractor
and the probability theorems from the public computation. -/
namespace Akita.Q4FullSlot
open Q4Program Q4FullPlan Q4FullPath Q4FullRules Q4Evidence Q4Application
  Q4Request Q4Semantics Q4Sources Q4DoubleCut Q4CleanOutput
noncomputable section
variable {k : ℕ} {r : Request} {net : Network k} {m : Q4System.Mode} {l : Script}
  (c : Inputs m r net) (q : Core c l)

structure Proof where
  T : Type
  model : Compare c.model T
  trace : Compare c.trace T
  hist : Compare c.hist T
  static : Static c
  inner : Internal c q

variable (h : Proof c q)

def slot : Slot m r net :=
  ⟨plan c q,h.T,h.model,h.trace,h.hist,rfl,.inr (rules c q h.static h.inner)⟩

/--
id: F6988
from: [I0823, F6584, F6732, F6734, F6986]
keywords: [two checkpoints, original comparison, early and late fee, extractor conditions]

The input to the extraction argument is now this specific
public plan with generated rules and the three source maps.
-/
theorem ready : Conditions (slot c q h) := conditions _

/--
id: F6989
from: [I0823, F6585, F6845, F6987, F6988]
keywords: [accepted clean path, comparison output, registered network, instability]

Here the only two possible alternatives to correctness along
a clean path are a comparison result and the original-mode
exception on the very same decoded trace.
-/
theorem result (y : Record c q) (t : clean (slot c q h) y) :
    Q4Report.result r net (c.report (fromFirst c q y).start) ∨
    Nonempty h.T ∨ (m=.head ∧ ¬Q4Early.Stable net.activation
      (Q4Raw.ext (c.raw (before c q y).2))) := by
  by_cases a : correct (plan c q) (path₁ y).start
  · exact Or.inl a
  have g := initialWitness c q h.static h.inner y t.1 t.2
  exact Or.inr (classify (plan c q) _ _ h.model g a)

/--
id: F6990
from: [I0823, F6737, F6989]
keywords: [recoded branch, matching registration, false report, comparison relation]

At matching registration the revised clean path proves the
complete report and strict decision, with no comparison or
unstable-lookup exception.
-/
theorem recoded (u : m=.revised) (y : Record c q)
    (t : clean (slot c q h) y) (a : matchAt (plan c q) y) :
    Q4Report.result r net (c.report (fromFirst c q y).start) := by
  have g := initialWitness c q h.static h.inner y t.1 t.2
  apply g.2 a
  intro x
  change m=.head at x
  rw [u] at x
  contradiction

end
end Akita.Q4FullSlot
