import Akita.Q4Partial

/-! I0804. Isolate the remaining event after the physical charge.
The resulting implications are for the existing reader mode. -/
namespace Akita.Q4Residual
open Q4Tape Q4Field Q4Fit Q4Partial Q4Bill Q4Signed Q4End Q4Unroll
  Q4Public Q4Semantics Q4Request Q4System Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {I : Type} [Fintype I]
variable (r : Request) (m : Network k) (a : Data r k Ω I)

def complete (w : Ω) :=
  Q4Physical.Input a.s a.file a.start w ∧
  (Low a.s.q w → Q4Physical.charge a.s a.file w=applied a.s w) ∧
  certified r m a.reader a.s.b.r.a w

def structured := Q4Forest.ordered a.s.b ∧ Q4End.Ready a.s a.start
def unresolved (p : Ω → Mask) (w : Ω) :=
  Q4Unroll.Headers a.s.b w ∧ Seen a.s.b p w ∧ ¬usable a.s.b.r.b.a p w
def clean (p : Ω → Mask) (w : Ω) := complete r m a w ∧ ¬unresolved r a p w

def plain : Ω → Mask := fun _ => linear 0

variable [Fintype Ω]

/--
id: F6442
from: [I0804, F6239, F6280, F6441, F6389]
keywords: [actual mode, report, signed equation, compatibility, early stability as conclusion]

Keep the three openings and the scalar charge. The early label
premise is gone from the starting event. Record what survives on
every branch and which branch reaches the whole integer claim.
-/
theorem stages (t : structured r a) (p : Ω → Mask) (d : Fixed a.s.b.r.b.a.z p) :
    Cost (Q E) oldLoss (complete r m a) (fun w =>
      Headers a.s.b w ∧ Seen a.s.b p w ∧
        (usable a.s.b.r.b.a p w → Done a.s.b w ∧ correct r m a.reader w)) := by
  have h (w) (g : complete r m a w) :=
    Q4Physical.reduce a.s a.file t.1 w g.1 g.2.1
  let B := fun w => complete r m a w ∧ Closed a.s w
  have b : Cost (Q E) 229 (complete r m a) B :=
    Q4Merge.keep (Q4End.close a.s t.2 h) (fun _ g => g)
  have c := body a.s.b p t.2.b d (S:=B) (by
    intro w g
    obtain ⟨x,u,l,_⟩ := h w g.1
    exact ⟨⟨x,u.b,l.b⟩,g.2.2,g.2.1⟩)
  apply b.chain (k:=3119056737)
  apply c.map
  intro w g bad
  exact ⟨g,fun v => bad ⟨g.2.2,v.1,fun e => ⟨v.2 e,fun u hu =>
    Q4Public.fixed _ _ _ _ (g.1.2.2 u hu) (v.2 e).2.1⟩⟩⟩

/--
id: F6443
from: [I0804, F6442, F6392]
keywords: [alternative coverage, application theorem, same price, existing packet]

Removing just this specific simultaneous residual event suffices
for the original ideal application price.
-/
theorem covered (t : structured r a) (p : Ω → Mask) (d : Fixed a.s.b.r.b.a.z p) :
    Cost (Q E) oldLoss (clean r m a p) (correct r m a.reader) := by
  apply (stages r m a t p d).map
  intro w g bad
  exact ⟨g.1,fun u => g.2 ⟨u.1,u.2.1,fun e => bad (u.2.2 e).2⟩⟩

omit [Fintype Ω] in
/--
id: F6444
from: [I0804, F6429, F6430, F6435, F6442]
keywords: [nonzero contribution, matched histogram, no quartet, existing mode, residual]

With the zero mask the remaining event entails a genuine
supported match, a nonzero contribution and the absence of a
compatible quartet for the posted input. An arbitrary unused
inconsistent slot alone is insufficient.
-/
theorem residual (w : Ω) (b : unresolved r a plain w) :
    let u := a.s.b.r.b.a
    let v := u.v w
    Q4Delta.covered v ∧ obs u w ∧ ¬witness v ∧ ¬Q4Lookup.stable v ∧
    u.z.get w≠0 ∧ ∃ i ∈ Q4Histogram.rows, u.h w i≠0 ∧ ∃ j, Q4Labels.unpack i=.inr j ∧
      Q4Early.label v.b.gate v.b.ext j≠Q4Early.atKey v.b.gate v.b.ext (Q4Early.key v.b.ext j) := by
  let u := a.s.b.r.b.a
  let v := u.v w
  have ne : Q4Delta.gap v.b (u.h w) (u.z.get w)≠0 := by
    intro e
    apply b.2.2
    left
    change Q4Delta.gap v.b (u.h w) (u.z.get w)=(linear 0).p.eval _
    rw [e,linear,Polynomial.eval_monomial,zero_mul]
  have z : ¬Q4Lookup.stable v := by
    intro t
    exact ne (by rw [Q4Delta.gap,Q4Delta.zero v.b (u.h w) t,mul_zero])
  exact ⟨b.2.1.1.2.2.2.1,b.2.1.1.2.2.1,fun e => b.2.2 (.inr e),z,
    Q4Delta.contributing _ _ _ ne⟩

omit [Fintype Ω] in
/--
id: F6445
from: [I0804, F6194, F6392, F6444]
keywords: [original premise, weaker exclusion, existing application, implication]

Every run covered by the earlier full consistency premise is
also covered here with the zero mask.
-/
theorem includes (w : Ω) (g : booked r m a.reader a.s a.file a.start w) :
    clean r m a plain w :=
  ⟨⟨g.1,g.2.1,g.2.2.2⟩,fun t => (residual r a w t).2.2.2.1
    ((Q4Body.stable a.s.b w g.1.2.2.1.b.toLinks).mpr g.2.2.1)⟩

end
end Akita.Q4Residual
