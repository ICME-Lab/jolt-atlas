import Akita.Q4Endpoint

/-! I0818. An original-mode residual requires simultaneous
equations of one recorded continuation. -/
namespace Akita.Q4ColumnPath
open Q4Field Q4Fit Q4Masks Q4Delta Q4Histogram Q4Labels Q4Early
  Q4Evidence Q4Application Q4CleanOutput Q4DoubleCut Q4ProtocolPay
  Q4Request Q4Semantics Q4System
open scoped Q4Field
noncomputable section
variable {n : ℕ} (f : Forecast n) (v : Input) (z : E) (h : Lines)

structure Residue : Prop where
  equalities : matched v z h
  allKeys : Q4Delta.covered v
  wrong : ¬Valid v
  noFour : ¬Q4Fit.witness v
  outside : ∀ p ∈ f.list, ¬fits v z h p
  weighted : gap v.b h z≠0
  nonzero : z≠0
  used : ∃ i ∈ rows, h i≠0 ∧ ∃ j, unpack i=.inr j ∧
    label v.b.gate v.b.ext j≠atKey v.b.gate v.b.ext (key v.b.ext j)

/--
id: F6859
from: [I0818, F6430, F6435, F6854, F6855, F6858]
keywords: [wrong target, weighted discrepancy, compatible quartet, contributing slot]

The zero forecast gives a nonzero weighted discrepancy and
an actual contributing row, even if no other mask was used.
-/
theorem residue (a : matched v z h) (t : ¬(Q4Masks.test v f).bad z)
    (u : ¬Valid v) : Residue f v z h := by
  obtain ⟨c,e⟩ := necessary _ _ a t
  have ne : gap v.b h z≠0 := by
    intro d
    exact e u _ f.zero (by simp [fits,linear,d])
  obtain ⟨x,y⟩ := contributing _ _ _ ne
  exact ⟨a,c,u,fun i => u (quartet v i),e u,ne,x,y⟩

variable {k : ℕ} {r : Request} {m : Network k} (c : Slot .head r m)
  {Ω I : Type} [Fintype I] (s : Q4Bill.Lane k Ω I) (w : Ω) (y : Case c.p)
  (g : Q4ModelSum.Spec I)

/-- These are properties of the original recorded equations.
The slot presents the same expressions even on unstable traces.
The extra test is a local analytical mark on the column. -/
structure Record : Prop where
  rule : Legacy c.p s w y g
  mark : clean c y → ¬(Q4Masks.test (s.b.r.b.a.v w) f).bad (s.b.r.b.a.z.get w)

structure Facts : Prop where
  late : Q4FirstCut.Good s.b w
  first : Q4Endpoint.Before w s.b
  discrepancy : Residue f (s.b.r.b.a.v w) (s.b.r.b.a.z.get w) (s.b.r.b.a.h w)

/--
id: F6860
from: [I0818, F6589, F6688, F6844, F6856, F6858, F6859]
keywords: [original payment, extracted trace, same histogram, necessary residual]

Use the actual signed functional on the unstable branch
as well. No word membership or label agreement is needed
to pay the matrix, header, head and histogram equations.
-/
theorem required (t : Record f c s w y g) (a : clean c y)
    (e : ¬Q4Application.stable c.p (traceValue c.p y)) : Facts f s w := by
  have h := t.rule
  have v := Q4Instantiate.openAt _ _ _ _ h.view
  have m : ¬Q4Body.early s.b w := by
    rw [Q4Body.early,h.view.id.1,v.2]
    exact e
  have x := Q4PayWire.initial s w g h.layout h.places h.assignment h.old
  obtain ⟨l,z⟩ := Q4RetainMatch.after w (notes₂ y) s _ h.second
    (safe _ _ _ a.1) h.layout h.wire v.1 x
  have b := Q4Endpoint.before w (notes₁ y) s.b h.first (safe _ _ _ a.2) h.branches
    (Q4FirstCut.restrict _ _ h.layout.links) h.checks h.old h.tops l m
  exact ⟨l,b,residue _ _ _ _ z (t.mark a) b.column⟩

end
end Akita.Q4ColumnPath
