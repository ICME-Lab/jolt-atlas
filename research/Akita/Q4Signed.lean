import Akita.Q4Low

/-! I0795. The scalar for the source of the thirty-round check
has no extra high coordinates. -/
namespace Akita.Q4Signed
open Q4Field Q4Tape Q4State Q4Low Q4High EntryPrices RowCheck Suffix Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*}
structure Tape (a : Ω → Candidate k) where
  coef : Ω → Cell → E
  goal : Ω → E
  x : Ω → V E 30
  t : Ω → E
  atPoint : Ω → E
  val : Ω → E

variable {a : Ω → Candidate k} (s : Tape a)
def raw (w : Ω) := vector (source (a w).x)
def Packet :=
  Q4Run.Run 2 (fun w y => project (vector (s.coef w)) y*project (raw (a:=a) w) y)
    s.goal s.x s.t
def residual (w : Ω) := s.goal w-∑ i, s.coef w i*source (a w).x i
def evaluator (w : Ω) := s.atPoint w=project (vector (s.coef w)) (s.x w)
def trueTrace (w : Ω) := s.val w=project (raw (a:=a) w) (s.x w)
def product (w : Ω) := s.t w=s.atPoint w*s.val w

variable [Fintype Ω] {P : Ω → Prop}

/--
id: F6232
from: [I0795, F5956, F6229, F6231]
keywords: [trace, physical coefficients, signed word, 30-round check]

A correct trace opening and an evaluation of the actual physical
coefficient table recover the complete signed scalar equation.
-/
theorem cost (r : Packet s) (ok : ∀ w, P w → product s w ∧ evaluator s w ∧ trueTrace s w) :
    Cost (Q E) 60 P (fun w => residual s w=0) := by
  apply (Q4Run.signed _ _ _ _ s.val s.atPoint _ r).map
  intro w g bad
  refine ⟨ok w g,fun t => bad (sub_eq_zero.mpr ?_)⟩
  exact t.trans (Q4Low.dot _ _)

structure Queries (a : Ω → Candidate k) where
  trace : Tape a
  hist : Ω → Hist
  model : Ω → Model
  high : Draw Ω Split
  fh : Fixed high hist
  fm : Fixed high model

variable (q : Queries a)
def Opened (w : Ω) := openAt (q.hist w) (q.high.get w).1 ∧
  openAt (q.model w) (q.high.get w).2 ∧ trueTrace q.trace w
def Low (w : Ω) := (q.hist w).values=trueLow (q.hist w) ∧
  (q.model w).values=trueLow (q.model w)

/--
id: F6233
from: [I0795, F6223, F6232, O0419]
keywords: [three joint queries, scalar openings, independent evaluation obligations]

These two losses are charged to the original event. Neither
one uses an ideal draw conditional on acceptance of a native frame.
-/
theorem queries (r : Packet q.trace)
    (ok : ∀ w, P w → Opened q w ∧ product q.trace w ∧ evaluator q.trace w) :
    Cost (Q E) 68 P (fun w => Low q w ∧ residual q.trace w=0) := by
  have hi := Q4High.cost q.high q.hist q.model q.fh q.fm (P:=P)
    fun w h => ⟨(ok w h).1.1,(ok w h).1.2.1⟩
  have lo := cost q.trace r (P:=P)
    fun w h => ⟨(ok w h).2.1,(ok w h).2.2,(ok w h).1.2.2⟩
  exact hi.both lo

end
end Akita.Q4Signed
