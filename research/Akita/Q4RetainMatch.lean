import Akita.Q4Masks

/-! I0818. Carry the actual late histogram, retaining the
full consequence of the pole test before forgetting it. -/
namespace Akita.Q4RetainMatch
open Q4Field Q4Question Q4Histogram Q4Fit Q4Lookup Q4Column
  Q4Guarded Q4SecondCut Q4Bill
open scoped Q4Field
noncomputable section
variable {Ω : Type*} (w : Ω) (b : Book)

/--
id: F6855
from: [I0818, F6414, F6511, F6513, F6533, F6534, F6844]
keywords: [actual histogram, guarded rational test, physical label equation]

The true bins and the scalar equation both hold on the
retained certificate. The decoded histogram may be arbitrary.
-/
theorem matchedAt (a : Transcript Ω) (r : Q4AfterColumn.Column a w b)
    (s : Safe b) (e : passed a w) : obs a w := by
  have h := Q4Column.lift _ _ _ _ _ _ _ _ e.1
  have q := Q4Rounds.Run.sound r.packets s (degree _ _ _ _ _ _) h.2
  rw [Q4Column.original] at q
  have t := s.affine r.separate q
  obtain ⟨u,x⟩ := r.pole
  refine ⟨s.read x.2 ⟨x.1,h.1,t.2⟩ (by decide) ?_,e.2.symm.trans t.1⟩
  intro bad v f
  rw [show Suffix.Q E=denom from Q4Field.size]
  exact Q4Guarded.second _ _ _ v (fun i hi => (f i hi).1) bad (fun i hi => (f i hi).2)

variable {k : ℕ} {I : Type} [Fintype I] (s : Lane k Ω I) (z : E)

/--
id: F6856
from: [I0818, F6535, F6553, F6556, F6558, F6560, F6562, F6563, F6855]
keywords: [root row, actual matched bins, retained prefix, same execution]

Derive the original late checkpoint property together with
the two histogram identities on the very same path.
-/
theorem after (r : Stage s w b z) (safe : Safe b) (l : Layout s w)
    (u : Wire s w) (e : Q4AtOpen.row s.q w z) (p : Payment s w (applied s w)) :
    Q4FirstCut.Good s.b w ∧ obs s.b.r.b.a w := by
  obtain ⟨low,h⟩ := Q4AtOpen.restore _ _ _ r.root safe e u.product l.evaluator
  have a := (p low).symm.trans h
  have y : Q4Cubic.passed s.r.v w := by
    refine ⟨u.cubic,?_⟩
    rw [Q4Cubic.prior,l.rows.2.2.2.2]
    exact a
  obtain ⟨d,g⟩ := Q4AtRow.restore _ _ _ _ _ _ r.rows safe l.rows y
  have t := Q4AtMatrix.restore _ _ _ r.matrix safe
    ((Q4Bill.restore s w l.links l.running l.model low).symm.trans d)
  obtain ⟨f,m⟩ := Q4AtMoments.moments w b s.b.m r.lookup.heads safe l.links.heads
    ⟨u.heads,(cancel s w l.running).symm.trans t⟩
  obtain ⟨old,q⟩ := Q4AfterColumn.roots w b s.b.r.b s.b.col r.lookup.lookup safe
    ((Q4Forest.guards s.b w l.links l.order).mpr u.denom) (l.links.beforeHead.symm.trans f)
  have v := matchedAt w b _ r.lookup.lookup.beginCheck safe q
  exact ⟨⟨g,m,l.links.late.symm.trans old,Q4Bridge.forget _ _ _ v.1 v.2⟩,v⟩

end
end Akita.Q4RetainMatch
