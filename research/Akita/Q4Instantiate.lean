import Akita.Q4Application

/-! I0808. Instantiate both local conditions on the mathematical
Qwen equations. All checks of the public prefix precede the row. -/
namespace Akita.Q4Instantiate
open Q4Question Q4Field Q4Application Q4DoubleCut Q4Request Q4Semantics
  Q4RootRow
open scoped Q4Field
noncomputable section
variable {k : ℕ} {r : Request} {m : Network k} (p : Plan r m)
  {Ω : Type*} {I : Type} [Fintype I] (s : Q4Bill.Lane k Ω I) (w : Ω) (y : Case p)

structure Read : Prop where
  id : Q4Public.describes r m (s.b.r.a w) (p.report (path₁ y).start)
  points : submitted s.q w=p.points y.path
  source : decoded s.q w=vectors p (cand₂ y)

omit [Fintype I] in
/--
id: F6589
from: [I0808, F6587, F6588]
keywords: [scalar row, decoded data, actual public points, trace projection]

The only native facts in this deduction are a prefix passing
its determined tests and Equation (202) for these sources.
-/
theorem openAt (l : Read p s w y) :
    Q4AtOpen.row s.q w (p.batch y.path) ∧ (s.b.r.a w).x=p.raw (traceValue p y) := by
  constructor
  · apply (align _ _ _).mp
    rw [l.source,l.points]
    exact y.row.2
  exact Q4RootRow.injective (congrArg Sources.trace l.source)

structure Old : Prop where
  view : Read p s w y
  middle : laterGoal p y ↔ Q4FirstCut.Good s.b w
  second : Q4SecondCut.Stage s w (notes₂ y) (p.batch y.path)
  layout : Q4SecondCut.Layout s w
  wire : Q4SecondCut.Wire s w
  paid : Q4SecondCut.Payment s w (Q4Bill.applied s w)
  first : Q4FirstCut.Stage s.b w (notes₁ y)
  branches : Q4AtRange.Original s.b.r.b s.b.range w (notes₁ y)
  checks : Q4FirstCut.Wire s.b w
  old : s.b.pr.old w=Q4Ranges.residual s.b.r.b s.b.range w
  tops : Q4Ranges.equations s.b.r.b w

structure New (d : Q4LastTag.Changes Ω) : Prop where
  view : Read p s w y
  middle : laterGoal p y ↔ Q4Conditional.Middle s.b w
  second : Q4Conditional.Back d w (notes₂ y) s (p.batch y.path)
  first : Q4Conditional.Front s.b d w (notes₁ y)

/--
id: F6590
from: [I0808, F6389, F6550, F6563, F6583, F6589]
keywords: [original mode, checkpoint local conditions, signed rule, reports]

Both fixed-candidate implications for the original equations.
No argument in this theorem removes the dictionary exception
in the statement of the first checkpoint.
-/
theorem original (mode : p.mode=.head)
    (run : ∀ y : Case p, active p y → ∃ w, Old p s w y) : Local (protocol p) := by
  apply localize
  · intro y a safe
    obtain ⟨w,h⟩ := run y a
    exact h.middle.mpr (Q4SecondCut.original _ _ _ _ h.second safe h.layout h.wire
      (openAt p s w y h.view).1 h.paid)
  intro y a safe e
  obtain ⟨w,h⟩ := run y a
  have u : Q4Body.early s.b w := by
    rw [Q4Body.early,h.view.id.1,(openAt p s w y h.view).2]
    exact a.2 mode
  have v := Q4FirstCut.original _ _ _ h.first h.branches safe h.checks
    (Q4FirstCut.restrict _ _ h.layout.links) h.old h.tops (h.middle.mp e) u
  exact Q4Public.fixed _ _ _ _ h.view.id v.2

/--
id: F6591
from: [I0808, F6389, F6573, F6574, F6583, F6585, F6589]
keywords: [revised protocol, two checkpoints, exact reports, full inference]

The revised mathematical replay supplies both local implications
without any restriction on the early trace. The opening suffix
is represented by the single combined row.
-/
theorem revised (d : Q4LastTag.Changes Ω)
    (run : ∀ y : Case p, active p y → ∃ w, New p s w y d) : Local (protocol p) := by
  apply localize
  · intro y a safe
    obtain ⟨w,h⟩ := run y a
    exact h.middle.mpr (Q4Conditional.back _ _ _ _ _ h.second safe
      (openAt p s w y h.view).1)
  intro y a safe e
  obtain ⟨w,h⟩ := run y a
  have v := Q4Conditional.front _ _ _ _ h.first safe (h.middle.mp e)
  exact Q4Public.fixed _ _ _ _ h.view.id v.2

end
end Akita.Q4Instantiate
