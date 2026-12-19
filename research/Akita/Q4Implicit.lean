import Akita.Q4Seeds

/-! I0792. The initial sum, both terminal reports, and the fixed
charges of the implicit prefix in their actual order. -/
namespace Akita.Q4Implicit
open Q4Field Q4Tape Q4Pairing Q4Bank Q4Contraction Q4Index Q4State
  Suffix EntryPrices Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω : Type*} {a : Ω → Candidate k}

structure Tape (src : Ω → Candidate k) where
  d : Ω → Plan
  r : Ω → Prices
  c : Draw Ω Seed
  beforeA : Fixed c src
  beforeD : Fixed c d
  old : Ω → E
  beforeOld : Fixed c old
  goal : Ω → E
  x : Ω → Point
  t : Ω → E
  state : Ω → E
  y : Ω → E
  rho : Draw Ω E

variable (b : Tape a)
def L (w : Ω) := first (a w) (b.d w) (b.c.get w)
def R (w : Ω) := Q4Contraction.second (a w) (b.d w) (b.r w) (b.c.get w)
def p (w : Ω) := probe (b.x w)
def adjust (w : Ω) := delta (a w) (b.d w) (b.c.get w) (p b w)
def posted (w : Ω) := b.state w+adjust b w
def residual (w : Ω) := b.old w+err (a w) (b.d w) (b.c.get w)
def base (w : Ω) :=
  residual b w+(total (a w) (b.d w) (b.r w) (b.c.get w)-b.goal w)
def discrepancy (w : Ω) :=
  b.y w-rhs (a w) (b.d w) (b.r w) (b.c.get w) (p b w)
def beforeScreen (w : Ω) := base b w+b.rho.get w*discrepancy b w
def Packet :=
  Q4Run.Run 2 (fun w x => project (L b w) x*project (R b w) x) b.goal b.x b.t ∧
  Fixed b.rho (base b) ∧ Fixed b.rho (discrepancy b)
def checked (w : Ω) := b.t w=b.state w*b.y w
def recovered (w : Ω) := b.old w=0 ∧ Q4Prior.All (a w) (b.d w)

variable {P : Ω → Prop} [Fintype Ω]

/--
id: F6179
from: [I0792, F5959, F6172, E05600]
keywords: [implicit product, deferred right endpoint, one scalar, prior discrepancy]

The prefix packet does not require a new scalar to authenticate
its first endpoint here. That value will come from the lookup.
-/
theorem separate (h : Packet b) :
    Cost (Q E) 1 (fun w => beforeScreen b w=0)
      (fun w => base b w=0 ∧ discrepancy b w=0) := by
  apply (Q4Carry.affine b.rho (base b) (discrepancy b) (fun _ => 0) (fun _ => 0)
    h.2.1 h.2.2 (fun _ _ => rfl) (fun _ _ => rfl)).map
  exact fun w eq z => ⟨by simpa only [mul_zero,add_zero] using eq,z⟩

/--
id: F6180
from: [I0792, F5955, F6168, F6171, F6179, F6044]
keywords: [deferred left endpoint, true inner product, 29 rounds, residual]

Restore the first operand using the corrected projected state
and remove the 29 rounds only once both factors have been read.
-/
theorem product (h : Packet b)
    (ok : ∀ w, P w → checked b w ∧ base b w=0 ∧ discrepancy b w=0 ∧
      Q4Prefix.projected (a w) (p b w)=posted b w) :
    Cost (Q E) 58 P (fun w => residual b w=0) := by
  apply (Q4Run.inner (L b) (R b) b.goal b.t b.x h.1).map
  intro w q bad
  obtain ⟨t,f,y,x⟩ := ok w q
  obtain ⟨u,v⟩ := ends (a w) (b.d w) (b.r w) (b.c.get w) (b.x w)
  constructor
  · change b.t w=b.state w*b.y w at t
    rw [L,R,u,v,lhs,t]
    unfold discrepancy p at y
    unfold posted adjust p at x
    rw [x,add_sub_cancel_right,sub_eq_zero.mp y]
  · intro g
    unfold L R at g
    rw [Q4Contraction.inner] at g
    rw [base,g,sub_self,add_zero] at f
    exact bad f

/--
id: F6181
from: [I0792, F6178, F6180, F5986]
keywords: [three row statistics, range residual, both terminal values, shared shift]

A proof of the corrected state can intervene between the first
scalar step and this step. Success and all its guards remain in P.
-/
theorem cost (h : Packet b)
    (ok : ∀ w, P w → checked b w ∧ base b w=0 ∧ discrepancy b w=0 ∧
      Q4Prefix.projected (a w) (p b w)=posted b w) :
    Cost (Q E) 77 P (recovered b) :=
  (product b h ok).chain (Q4Seeds.cost b.c a b.d b.old b.beforeA b.beforeD
    b.beforeOld (fun _ q => q))

end
end Akita.Q4Implicit
