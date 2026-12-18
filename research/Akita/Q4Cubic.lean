import Akita.Q4Degree

/-! I0792. A full 17-round cubic packet with actual interpolation
on all 47 inputs and a shared terminal challenge for the 32 claims. -/
namespace Akita.Q4Cubic
open Q4Formula Q4Field Q4Tape Q4Cube EntryPrices RowCheck Suffix Finset
open scoped Q4Field
noncomputable section

abbrev Point := V E 17
abbrev Site := Row 17
structure Table where
  x : Site → Words
  y : Site → Known
  z : E
  rho : E
  eta : E
  tags : Tags

variable (a : Table)
def report (r : Point) (i : Fin 32) := project (fun j => a.x j i) r
def computed (r : Point) (i : Fin 15) := project (fun j => a.y j i) r
def test (r : Point) :=
  Q4Formula.eval a.z a.rho a.eta a.tags (report a r) (computed a r)
def actual (j : Site) :=
  Q4Formula.eval a.z a.rho a.eta a.tags (a.x j) (a.y j)

/--
id: F6140
from: [I0792, F5947, F6139]
keywords: [row sumcheck, interpolation, cubic, partial challenges, public inputs]

All shifted tables and their challenges are fixed when the
first round starts. Every remaining univariate is at most cubic.
-/
theorem degree : Low 3 17 (test a) :=
  Q4Degree.cubic (v:=report a) (p:=computed a)
    (fun _ => mle _) (fun _ => mle _) _ _ _ _

/--
id: F6141
from: [I0792, F5948, F6133]
keywords: [Boolean corners, active and padded positions, row sum]

The sum at the start is over the true 131072 row addresses.
-/
theorem sum : total (test a)=∑ j, actual a j := by
  apply sum_congr rfl
  intro i _
  have x : report a (corner i)=a.x i := funext fun j => vertex (fun t => a.x t j) i
  have y : computed a (corner i)=a.y i := funext fun j => vertex (fun t => a.y t j) i
  rw [test,x,y,actual]

variable {Ω : Type*}
structure Tape (Ω : Type*) where
  a : Ω → Table
  x : Ω → Point
  g : Ω → E
  t : Ω → E
  u : Ω → Words
  r : Draw Ω Words
  old : Ω → E

variable (b : Tape Ω)
def errors (w : Ω) := b.u w-report (b.a w) (b.x w)
def prior (w : Ω) := b.old w+b.g w
def Packet :=
  Q4Run.Run 3 (fun w => test (b.a w)) b.g b.x b.t ∧
  Fixed b.r (prior b) ∧ Fixed b.r (errors b)
def passed (w : Ω) :=
  b.t w=Q4Formula.eval (b.a w).z (b.a w).rho (b.a w).eta (b.a w).tags
    (b.u w) (computed (b.a w) (b.x w)) ∧
  prior b w+AffineBatch.form (errors b w) (b.r.get w)=0

variable [Fintype Ω] {P : Ω → Prop}

/--
id: F6142
from: [I0792, F6056, F5954, F6140, F6141]
keywords: [cubic packet, old scalar, true terminal reports, omitted slope, 52 units]

Allow arbitrary earlier residuals and require their sum with the
announced initial goal to be fixed before the last vector. The
inner sum is replaced by its genuine value on the same tape.
-/
theorem cost (run : Packet b) (ok : ∀ w, P w → passed b w) :
    Cost (Q E) 52 P (fun w => b.old w+∑ j, actual (b.a w) j=0) := by
  have start : Cost (Q E) 1 P (fun w => prior b w=0 ∧ b.t w=test (b.a w) (b.x w)) := by
    apply (Q4Merge.tags b.r (prior b) (errors b) run.2.1 run.2.2).map
    intro w p bad
    obtain ⟨eq,h⟩ := ok w p
    refine ⟨h,fun e => bad ⟨e.1,?_⟩⟩
    have x : b.u w=report (b.a w) (b.x w) := sub_eq_zero.mp e.2
    rw [eq,x,test]
  apply Cost.chain start (k:=17*3)
  apply (run.1.cost fun w => degree (b.a w)).map
  intro w h bad
  refine ⟨h.2,fun e => bad ?_⟩
  rw [← sum,← e]
  exact h.1

end
end Akita.Q4Cubic
