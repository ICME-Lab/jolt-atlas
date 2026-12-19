import Akita.Q4FullPath

/-! I0823. Isolate the internal computation, independently of
the two segment books and of the suffix opening. -/
namespace Akita.Q4FullRules
open Q4Question Q4Program Q4FullPlan Q4FullPath Q4Application Q4DoubleCut Q4Transit
  Q4Handoff Q4Request Q4Semantics Q4OpenTail
noncomputable section
set_option maxHeartbeats 900000
variable {k : ℕ} {r : Request} {net : Network k} {m : Q4System.Mode} {l : Script}
  (c : Inputs m r net) (q : Core c l)

/-- The previous path is available for its public gates only.
The core is evaluated before the optional extra test. -/
def Internal :=
  ∀ (x : Late c) (v : After c) (b : Book) (o : Offer),
    Q4RootFlow.valid (start c x.x.start) x.x.log →
    v.1.1=c.model.decode c.ref.state →
    Safe b → Gives b v (inner c q x) o → received (source c x.x.start v) o →
    useWords (first c x.x.start v.1) m →
    Q4FrontRead.Return (kind m) (front (c.lead x.x.start)) (first c x.x.start v.1)
      (readFirst c x.x)

/--
id: F6985
from: [I0823, F6977, F6981, F6982, F6983]
keywords: [second local implication, active words, same registered model, public gate]

The internal theorem has no root equation, no proof of the first
segment and no book membership assumptions as inputs. The actual
chronology supplies all annotations in both segments.
-/
theorem lateStep (a : Static c) (h : Internal c q) (y : Record c q)
    (u : active (plan c q) y) (b : Safe (notes₂ y)) :
    laterGoal (plan c q) y := by
  let x : Late c := y.path.start
  let v := after c q y
  exact Q4Handoff.restore (w:=v) (b:=notes₂ y) (i:=c.lead x.x.start) (m:=m) (y:=readFirst c x.x)
    (d:=source c x.x.start) (q:=inner c q x) (z:=readLast c q y.path)
    (lastRun c q y) b (a.words x.x.start v.1.2) (a.bit x.x.start v.1.2) (row c q y a)
    (h x v (notes₂ y) (readLast c q y.path).offer y.row.1.1 u.1 b)

/--
id: F6986
from: [I0823, F6583, F6984, F6985]
keywords: [two chronological policies, public readout, item vii, full local proof]

The local checkpoint conditions follow directly, with no
hypothesis on a prior replay map or a prior segment policy.
-/
theorem rules (a : Static c) (h : Internal c q) :
    Local (protocol (plan c q)) :=
  localize _ (lateStep c q a h) (fun y => earlyStep c q y a)

/--
id: F6987
from: [I0823, F6580, F6581, F6582, F6844, F6986]
keywords: [ordinary path, same states, extracted early relation, clean questions]

A single ordinary certificate on which no charged visit occurs
gives the original witness including validity at its initial root.
-/
theorem initialWitness (a : Static c) (h : Internal c q) (y : Record c q)
    (d : Q4CleanOutput.clear (protocol (plan c q)).tail y.path (cand₂ y))
    (e : Q4CleanOutput.clear (protocol (plan c q)).head (path₁ y) (cand₁ y)) :
    Witness (protocol (plan c q)) (path₁ y).start y.src.1 := by
  have f := rules c q a h
  let z : Y₂ (protocol (plan c q)) := ⟨y,f.second y (Q4CleanOutput.safe _ _ _ d)⟩
  exact witness ⟨z,f.first z (Q4CleanOutput.safe _ _ _ e)⟩

end
end Akita.Q4FullRules
