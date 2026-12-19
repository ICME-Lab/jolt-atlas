import Akita.Q4AtScore

/-! I0807. Recover the corrected prefix endpoint and the old
range error by the tests on the first segment alone. -/
namespace Akita.Q4AtPrefix
open Q4Question Q4LocalTests Q4Field Q4Implicit Q4Contraction
  Q4State Q4Body Q4Unroll EntryPrices
open scoped Q4Field
noncomputable section

variable {Ω : Type*} {k : ℕ} {a : Ω → Candidate k} (q : Tape a) (w : Ω) (b : Book)
structure Packet : Prop where
  probe : Seen b 19 (recovered q w)
    (fun y => q.old w+err (a w) (q.d w) y=0) (q.c.get w)
  inner : Q4Rounds.Run b 2 (fun y => project (L q w) y*project (R q w) y)
    (q.goal w) (q.x w) (q.t w)
  tag : Seen b 1 (base q w=0 ∧ discrepancy q w=0)
    (fun z => base q w+z*discrepancy q w=0+z*0) (q.rho.get w)

/--
id: F6546
from: [I0807, F6168, F6171, F6178, F6180, F6509, F6511, F6515]
keywords: [prefix, first segment, joint seed, two endpoints, 29 rounds]

Once the true projected left operand is known, the last scalar,
the inner product and the seed restore the old residual.
-/
theorem restore (run : Packet q w b) (safe : Safe b) (t : checked q w)
    (x : Q4Prefix.projected (a w) (p q w)=posted q w) (ok : beforeScreen q w=0) :
    recovered q w := by
  obtain ⟨f,y⟩ := safe.affine run.tag (by simpa only [mul_zero,add_zero] using ok)
  have g := Q4Rounds.inner safe _ _ run.inner (by
    obtain ⟨u,v⟩ := ends (a w) (q.d w) (q.r w) (q.c.get w) (q.x w)
    change q.t w=q.state w*q.y w at t
    rw [L,R,u,v,lhs,t]
    unfold discrepancy p at y
    unfold posted adjust p at x
    rw [x,add_sub_cancel_right,sub_eq_zero.mp y])
  unfold L R at g
  rw [Q4Contraction.inner] at g
  rw [base,g,sub_self,add_zero] at f
  exact safe.localCost run.probe f (by decide)
    (Q4Seeds.cost (self _) (fun _ => a w) (fun _ => q.d w) (fun _ => q.old w)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => h))

variable (s : Lane k Ω)

def mass := Rectangle b (Q4Prefix.projected (s.r.a w) (s.r.p w)-s.r.s w)
  (Q4Coefficients.errors (s.r.a w)) (s.r.q.get w)

def cubic :=
  let v := s.r.b.a.v w
  Seen b 3 (Q4Lookup.stable v → Q4Histogram.Valid v) (Q4Bridge.Boundary v)
    (s.r.b.a.z.get w)

def boundary := Q4Bridge.Boundary (s.r.b.a.v w) (s.r.b.a.z.get w)

/--
id: F6547
from: [I0807, F6043, F6044, F6530, F6540]
keywords: [lookup, projected state, two masses, stable labels, histogram-free cut]

In the first segment, use only the original occurrence data
and posted cubic to recover both mass checks and the left report.
-/
theorem read (u : mass w b s) (t : cubic w b s) (safe : Safe b)
    (l : Q4Joined.Layout s.r w) (ok : boundary w s) (e : early s w) : Found s w := by
  have fixed : Q4Lookup.stable (s.r.b.a.v w) := by
    unfold Q4Lookup.stable
    rw [l.2.1.1]
    exact e
  have f := Q4Bridge.recover _ _ safe t ok fixed
  have a := rectangle safe u (Q4Coefficients.equation _ _ _ l.2 f)
  exact ⟨f,Q4Coefficients.allMass _ a.2,sub_eq_zero.mp a.1⟩

end
end Akita.Q4AtPrefix
