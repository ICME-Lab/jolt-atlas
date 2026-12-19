import Akita.Q4Bundled

/-! I0815. Projection bounds when a single query can
reveal one work word and an entire vector of coordinates. -/
namespace Akita.Q4Sized
open Q4BlocksPaid Q4SoundReport Q4HashCost Q4Forward Q4Reduced Q4Experiment
  Q4System Q4Request Q4Semantics Q4Guarded Q4Overhead Q4ProjectWork
noncomputable section
set_option exponentiation.threshold 2048
set_option maxRecDepth 4096

variable {w n k Q : ℕ} {Z : Type} [Fintype Z] [Nonempty Z] {r : Request}
  {m : Network k} {v : Mode} (p j : Simulation w n Z v r m) (c : Check)
  (s : Receipt (lane p).g)
  {μ : Kernel (lane p)} {ν : Kernel (lane j)} {e f y : ℝ} (hw : 128≤w)
  (hn : n≤Q4SetupPrefix.n) (u : 1≤Q) (a : Paper (lane p) μ e)
include hw hn u a s

/--
id: F6796
from: [I0815, F6745, F6747, F6749, F6777, F6778, F6794]
keywords: [full fold vector, single Qwen proof, conditional work, 120 bits]

Use one attempted key for an entire vector, with the digest
transfer applied to the same outer simulation.
-/
theorem single (t : Coupled y (singleEvent (lane p) c) Q)
    (cap : ∀ x, calls s x≤Q) :
    let h := rate (lane p) μ e
    y*denom≤232*(Q:ℝ)+factor*h+tail+digest Q ∧
    (h≤23*(Q:ℝ) → y*2^120≤Q) ∧ (h≤268435223*(Q:ℝ) → y*2^100≤Q) := by
  letI : Nonempty (Q4Admission.RealTape w n Z) :=
    ⟨(fun _ => ⟨0,by positivity⟩,Classical.ofNonempty)⟩
  have q := Q4Bundled.one hw hn s (reduction (lane p) μ (Q4SoundReport.one _ c) a) cap
  rw [Q4SoundReport.residual] at q
  have z := Q4HashCost.add t q
  exact ⟨z,fun h => level (d:=232) (k:=23) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=232) (k:=268435223) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide)⟩

variable (rj : Receipt (lane j).g) (b : Paper (lane j) ν f)
include b rj

/--
id: F6797
from: [I0815, F6745, F6748, F6749, F6777, F6778, F6795]
keywords: [full fold vector, paired Qwen proof, shared budget, 121 bits]

The joint author budget counts each domain's ordinary
addresses and attempted nonce keys even before success.
-/
theorem pair (t : Coupled y (jointEvent (lane p) (lane j) c) Q)
    (cap : ∀ x, calls s x+calls rj x≤Q) :
    let h := (rate (lane p) μ e+rate (lane j) ν f)/2
    y*denom≤116*(Q:ℝ)+factor*h+tail+digest Q ∧
    (h≤11*(Q:ℝ) → y*2^121≤Q) ∧ (h≤139*(Q:ℝ) → y*2^120≤Q) ∧
    (h≤268435339*(Q:ℝ) → y*2^100≤Q) := by
  letI : Nonempty (Q4Admission.RealTape w n Z) :=
    ⟨(fun _ => ⟨0,by positivity⟩,Classical.ofNonempty)⟩
  have g := Q4SoundReport.two (lane p) (lane j) c
  have q := Q4Bundled.two hw hn s (reduction _ μ g.1 a) rj (reduction _ ν g.2 b) cap
  rw [Q4SoundReport.residual,Q4SoundReport.residual] at q
  have z := Q4HashCost.add t q
  exact ⟨z,fun h => level (d:=116) (k:=11) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=116) (k:=139) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide),
    fun h => level (d:=116) (k:=268435339) u (by decide)
      (by simpa using h) (by simpa using z) t.cap (by decide) (by decide)⟩

end
end Akita.Q4Sized
