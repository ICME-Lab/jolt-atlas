import Akita.Q4HashCost

/-! I0814. Conditional work bounds for one common typed
digest simulation. A paired event pays once for both domains. -/
namespace Akita.Q4Compressed
open Q4SoundReport Q4HashCost Q4Forward Q4Reduced Q4Experiment
  Q4System Q4Request Q4Semantics Q4Guarded Q4Overhead Q4ProjectWork
noncomputable section
set_option exponentiation.threshold 2048
set_option maxRecDepth 4096

variable {w n k Q : ℕ} {Z : Type} [Fintype Z] [Nonempty Z] {r : Request}
  {m : Network k} {v : Mode} (p j : Simulation w n Z v r m) (c : Check)
  {μ : Kernel (lane p)} {ν : Kernel (lane j)} {e f y : ℝ} (hw : 128≤w)
  (hn : n≤Q4SetupPrefix.n) (u : 1≤Q) (a : Paper (lane p) μ e)
include hw hn u a

/--
id: F6779
from: [I0814, F6750, F6774, F6777, F6778]
keywords: [hashed prefix, conditional soundness, single proof, no verifier intercept]

Here y is the probability of a false accepted report in the
compressed experiment. The width and setup conditions concern
the original two input estimates before admission.
-/
theorem single (t : Coupled y (singleEvent (lane p) c) Q)
    (cap : ∀ x, (p.ledger x).sent.card≤Q) :
    let h := rate (lane p) μ e
    y*denom≤232*(Q:ℝ)+factor*h+tail+digest Q ∧
    (h≤23*(Q:ℝ) → y*2^120≤Q) ∧ (h≤268435223*(Q:ℝ) → y*2^100≤Q) := by
  letI : Nonempty (Q4Admission.RealTape w n Z) :=
    ⟨(fun _ => ⟨0,by positivity⟩,Classical.ofNonempty)⟩
  have q := Q4SoundReport.single (lane p) c hw hn u a cap
  have z := Q4HashCost.add t q.1
  exact ⟨z,fun h => level (d:=232) (k:=23) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=232) (k:=268435223) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide)⟩

variable (b : Paper (lane j) ν f)
include b

/--
id: F6780
from: [I0814, F6751, F6774, F6777, F6778]
keywords: [hashed entries, two projections, combination, digest allowance, 121 bits]

The two projections report one common statement. All hash
predictions are counted on their common experiment, including
those by the two verifying continuations.
-/
theorem pair (t : Coupled y (jointEvent (lane p) (lane j) c) Q)
    (cap : ∀ x, (p.ledger x).sent.card+(j.ledger x).sent.card≤Q) :
    let h := (rate (lane p) μ e+rate (lane j) ν f)/2
    y*denom≤116*(Q:ℝ)+factor*h+tail+digest Q ∧
    (h≤11*(Q:ℝ) → y*2^121≤Q) ∧ (h≤139*(Q:ℝ) → y*2^120≤Q) ∧
    (h≤268435339*(Q:ℝ) → y*2^100≤Q) := by
  letI : Nonempty (Q4Admission.RealTape w n Z) :=
    ⟨(fun _ => ⟨0,by positivity⟩,Classical.ofNonempty)⟩
  have q := Q4SoundReport.pair (lane p) (lane j) c hw hn u a b cap
  have z := Q4HashCost.add t q.1
  exact ⟨z,fun h => level (d:=116) (k:=11) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=116) (k:=139) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=116) (k:=268435339) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide)⟩

end
end Akita.Q4Compressed
