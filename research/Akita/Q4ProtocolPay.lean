import Akita.Q4PayWire

/-! I0810. Two local reductions with explicit signed messages. -/
namespace Akita.Q4ProtocolPay
open Q4Field Q4Application Q4DoubleCut Q4Request Q4Semantics Q4Instantiate
  Q4PayWire
open scoped Q4Field
noncomputable section
variable {k : ℕ} {r : Request} {m : Network k} (p : Plan r m)
  {Ω : Type*} {I : Type} [Fintype I] (s : Q4Bill.Lane k Ω I) (w : Ω)
  (y : Case p) (f : Q4ModelSum.Spec I)

structure Legacy : Prop where
  view : Read p s w y
  middle : laterGoal p y ↔ Q4FirstCut.Good s.b w
  second : Q4SecondCut.Stage s w (notes₂ y) (p.batch y.path)
  layout : Q4SecondCut.Layout s w
  wire : Q4SecondCut.Wire s w
  places : Q4LedgerPay.Layout s w f
  assignment : Q4PayWire.write s w (Q4LedgerPay.old s w f)
  first : Q4FirstCut.Stage s.b w (notes₁ y)
  branches : Q4AtRange.Original s.b.r.b s.b.range w (notes₁ y)
  checks : Q4FirstCut.Wire s.b w
  old : s.b.pr.old w=Q4Ranges.residual s.b.r.b s.b.range w
  tops : Q4Ranges.equations s.b.r.b w

structure Changed (d : Q4LastTag.Changes Ω) : Prop where
  view : Read p s w y
  middle : laterGoal p y ↔ Q4Conditional.Middle s.b w
  second : Later s w f d (notes₂ y) (p.batch y.path)
  first : Q4Conditional.Front s.b d w (notes₁ y)

/--
id: F6691
from: [I0810, F6590, F6688]
keywords: [original lane, signed vector, explicit replay, two segments]

No scalar payment implication is assumed. The original
dictionary exception is still in the initial goal.
-/
theorem original (mode : p.mode=.head)
    (run : ∀ y : Case p, active p y → ∃ w f, Legacy p s w y f) :
    Local (protocol p) := by
  apply Q4Instantiate.original p s mode
  intro y a
  obtain ⟨w,f,h⟩ := run y a
  exact ⟨w,h.view,h.middle,h.second,h.layout,h.wire,
    Q4PayWire.initial s w f h.layout h.places h.assignment h.old,
    h.first,h.branches,h.checks,h.old,h.tops⟩

/--
id: F6692
from: [I0810, F6389, F6573, F6583, F6589, F6690]
keywords: [revised protocol, signed vector, explicit replay, unconditional source]

The revised mathematical equations with the specified
price assignments discharge both local implications, even
if the initial array would not define a stable dictionary.
-/
theorem revised (d : Q4LastTag.Changes Ω)
    (run : ∀ y : Case p, active p y → ∃ w f, Changed p s w y f d) :
    Local (protocol p) := by
  apply localize
  · intro y a safe
    obtain ⟨w,f,h⟩ := run y a
    exact h.middle.mpr (Q4PayWire.back _ _ _ _ _ _ h.second safe
      (openAt p s w y h.view).1 fun g => (h.first.full g).2.2.2)
  intro y a safe e
  obtain ⟨w,_,h⟩ := run y a
  have v := Q4Conditional.front _ _ _ _ h.first safe (h.middle.mp e)
  exact Q4Public.fixed _ _ _ _ h.view.id v.2

end
end Akita.Q4ProtocolPay
