import Akita.Q4FirstCut

/-! I0807. End the late lookup and rotary obligations at the
histogram-free cut. -/
namespace Akita.Q4AtMoments
open Q4Field Q4Question Q4LocalTests Q4Mixed Finset
open Q4State (Candidate)
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (w : Ω) (b : Book)

def central {n : ℕ} (t : Tape Ω E n) :=
  Seen b 2 (t.v w 1=middle (t.data w))
    (fun z => t.v w 0+z*t.v w 1+z^2*t.v w 2=
      ∑ j, first (t.data w) z j*second (t.data w) z j) (t.z.get w)

/--
id: F6552
from: [I0807, F5490, F6086, F6508]
keywords: [rotary, middle coefficient, nuisance coefficients, fixed quadratic]

The middle coefficient is the only claim needed. Both outside
coefficients may be arbitrary before the test.
-/
theorem recover {n : ℕ} (t : Tape Ω E n) (r : central w b t) (safe : Safe b)
    (e : g t w=∑ i, l t w i*h t w i) : t.v w 1=middle (t.data w) := by
  apply safe.read r _ (by decide)
  · exact RotaryMixed.risk univ (t.data w).y (t.data w).p (t.data w).q (t.data w).a
      (t.v w 0) (t.v w 1) (t.v w 2)
  · unfold g l h at e
    rw [← e]
    ring

variable {a : Ω → Candidate k} (m : Q4Moments.Tape a)
structure Stage : Prop where
  tags : Rectangle b (-Q4Moments.earlier m w) (Q4Overlay.error (a w)) (m.x.get w)
  center : central w b m.m
  merged : Q4Rounds.Merged m.m.m (l m.m) (h m.m) (g m.m) m.m.old w b

/--
id: F6553
from: [I0807, F5917, F6106, F6107, F6516, F6540, F6552]
keywords: [seven moment families, rotary, mixed table, previous residual]

All head equations follow from three block tests and the 28
ordinary product rounds. Retain the preceding residual.
-/
theorem moments (r : Stage w b m) (safe : Safe b)
    (ly : Q4Moments.layout m w) (ok : passed m.m w) :
    Q4Moments.earlier m w=0 ∧ Q4Twist.Clear (a w) := by
  obtain ⟨u,z⟩ := Q4Rounds.two _ _ _ _ _ _ safe r.merged ok.1 ok.2
  have v := recover w b _ r.center safe z
  rw [ly.2,v,ly.1,Q4Moments.restore] at u
  have y := rectangle safe r.tags (by unfold Q4Moments.earlier; linear_combination -u)
  refine ⟨neg_eq_zero.mp y.1,?_⟩
  intro g i j
  apply Q4Field.constants.1
  rw [map_zero]
  exact y.2 (g,j) i

variable (s : Q4Body.Lane k Ω)
structure After : Prop where
  lookup : Q4AfterColumn.Stage w b s.r.b s.col
  heads : Stage w b s.m

/--
id: F6554
from: [I0807, F6279, F6536, F6553]
keywords: [histogram checkpoint, rotary, denominator, return conditions]

The only guard at the five fraction roots is nonzero denominators.
With the earlier headers restored, no extracted histogram remains
in the result.
-/
theorem afterLookup (r : After w b s) (safe : Safe b)
    (d : s.r.b.d=Q4Forest.layout) (ly : Q4Body.Links s w)
    (nz : ∀ j, (s.r.b.q w j).2≠0)
    (e : s.m.m.m.t w=s.m.m.m.u w*s.m.m.m.v w)
    (x : Q4Body.residual s w=0) (a : Q4Unroll.Headers s w) :
    Q4FirstCut.Good s w := by
  obtain ⟨z,t⟩ := moments w b s.m r.heads safe ly.heads ⟨e,x⟩
  obtain ⟨p,q⟩ := Q4AfterColumn.restore w b s.r.b s.col r.lookup safe
    ((Q4Forest.guards s w ly d).mpr nz) (ly.beforeHead.symm.trans z)
  exact ⟨a,t,ly.late.symm.trans p,q⟩

end
end Akita.Q4AtMoments
