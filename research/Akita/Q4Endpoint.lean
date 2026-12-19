import Akita.Q4RetainMatch

/-! I0818. Trace the consequences of the simultaneous local
loss exclusions before the column. The right endpoint is
authenticated independently of the left one. -/
namespace Akita.Q4Endpoint
open Q4Question Q4Field Q4Implicit Q4Contraction Q4State Q4Body
  Q4AtPrefix Q4Unroll EntryPrices
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} {a : Ω → Candidate k}
  (q : Tape a) (w : Ω) (b : Book)

structure Forced : Prop where
  old : q.old w≠0
  lines : base q w=0 ∧ discrepancy q w=0
  probe : residual q w≠0
  product : q.t w≠project (L q w) (q.x w)*project (R q w) (q.x w)
  right : q.y w≠0
  left : Q4Prefix.projected (a w) (p q w)≠posted q w

/--
id: F6857
from: [I0818, F6511, F6515, F6546, F6844]
keywords: [prefix product, fixed residual, right endpoint, corrected projection]

If the old residual is nonzero, the true right endpoint
is nonzero and the discrepancy in the adjusted left
endpoint is necessary on this clean path.
-/
theorem required (r : Q4AtPrefix.Packet q w b) (s : Safe b) (t : checked q w)
    (ok : beforeScreen q w=0) (e : q.old w≠0) : Forced q w := by
  have z := s.affine r.tag (by simpa only [mul_zero,add_zero] using ok)
  have j : residual q w≠0 := by
    intro h
    exact e (s.localCost r.probe h (by decide)
      (Q4Seeds.cost (self _) (fun _ => a w) (fun _ => q.d w) (fun _ => q.old w)
        (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => h))).1
  have g : q.t w≠project (L q w) (q.x w)*project (R q w) (q.x w) := by
    intro v
    have qv := Q4Rounds.inner s _ _ r.inner v
    unfold L R at qv
    rw [Q4Contraction.inner] at qv
    have y := z.1
    rw [base,qv,sub_self,add_zero] at y
    exact j y
  refine ⟨e,z,j,g,?_,fun x => e (restore q w b r s t x ok).1⟩
  intro h
  apply g
  have eq := (ends (a w) (q.d w) (q.r w) (q.c.get w) (q.x w)).2
  have v := z.2
  unfold discrepancy p at v
  change q.t w=q.state w*q.y w at t
  rw [t,R,eq,← sub_eq_zero.mp v,h,mul_zero,mul_zero]

variable (s : Lane k Ω)

structure Before : Prop where
  scores : Scored s w
  endpoints : Forced s.pr w
  state : Q4Prefix.projected (s.r.a w) (s.r.p w)≠s.r.s w
  mass : Q4Prefix.projected (s.r.a w) (s.r.p w)-s.r.s w+
    Q4Bilinear.mix (Q4Coefficients.errors (s.r.a w)) (s.r.q.get w)≠0
  column : ¬Q4Histogram.Valid (s.r.b.a.v w)

/--
id: F6858
from: [I0818, F6018, F6043, F6538, F6540, F6545, F6857]
keywords: [unstable labels, prior range, wrong column, modular score, mass projection]

On an unstable original trace all five conditions are
simultaneous. In particular the column target itself must
be wrong, even before computing the aggregate gap.
-/
theorem before (r : Q4FirstCut.Stage s w b) (safe : Safe b)
    (d : Q4AtRange.Original s.r.b s.range w b)
    (l : Q4FirstCut.Layout s w) (u : Q4FirstCut.Wire s w)
    (o : s.pr.old w=Q4Ranges.residual s.r.b s.range w)
    (a : Q4Ranges.equations s.r.b w) (g : Q4FirstCut.Good s w)
    (e : ¬early s w) : Before w s := by
  have ne : s.pr.old w≠0 := fun h => e ((Q4Raw.bounded l.auth.1
    (Q4AtRange.original _ _ _ _ d safe a (o.symm.trans h))).2 _)
  obtain ⟨z,v⟩ := Q4AtScore.restore s.v w b r.score safe l.list ⟨u.vote,g.score⟩
  have y := required s.pr w b r.prefixCheck safe u.prefixCheck (l.screen.symm.trans z) ne
  have x : Q4Prefix.projected (s.r.a w) (s.r.p w)≠s.r.s w := by
    rw [l.point,l.state]
    exact y.left
  have m : Q4Prefix.projected (s.r.a w) (s.r.p w)-s.r.s w+
      Q4Bilinear.mix (Q4Coefficients.errors (s.r.a w)) (s.r.q.get w)≠0 :=
    fun f => x (sub_eq_zero.mp (Q4LocalTests.rectangle safe r.mass f).1)
  exact ⟨v,y,x,m,fun t => m (Q4Coefficients.equation _ _ _ l.auth.2 t)⟩

end
end Akita.Q4Endpoint
