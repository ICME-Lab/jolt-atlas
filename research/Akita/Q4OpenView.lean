import Akita.Q4FrontRead

/-! I0822. Public points on three private grids and one scalar row. -/
namespace Akita.Q4OpenView
open Q4Field Q4Low Q4High Q4RootRow EntryPrices Suffix RowCheck
open scoped Q4Field
noncomputable section

structure Posted (m n : ℕ) where
  low : V E m
  values : Row n → E
structure Start where
  h : Posted 18 8
  m : Posted 30 2
structure Data where
  h : Row 8 → Row 18 → Base
  x : Q4Raw.Raw
  m : Row 2 → Row 30 → Base
structure Out where
  u : Q4Ordinary.Out 30
  v : E
  high : Split
  z : E

def unwrap {m n : ℕ} (a : Grid (m+n)) (j : Row n) (i : Row m) :=
  a (Fin.appendEquiv m n (i,j))
def data (h : Grid 26) (x : Q4Raw.Raw) (m : Grid 32) : Data := ⟨unwrap h,x,unwrap m⟩
def hist (p : Start) (d : Data) : Hist := ⟨d.h,p.h.low,p.h.values⟩
def model (p : Start) (d : Data) : Model := ⟨d.m,p.m.low,p.m.values⟩
def vectors (d : Data) : Sources :=
  ⟨grid (i:=18) (j:=8) ⟨d.h,0,0⟩,signed d.x,grid (i:=30) (j:=2) ⟨d.m,0,0⟩⟩

/--
id: F6954
from: [I0822, F6220, F6587]
keywords: [evaluation grids, point splitting, complete sources, independent of low reports]

Grouping a decoded grid into blocks and then flattening it
again is exact, independent of any claim on these blocks.
-/
theorem flat {m n : ℕ} (a : Grid (m+n)) (v : Posted m n) :
    grid (i:=m) (j:=n) ⟨unwrap a,v.low,v.values⟩=a := by
  funext r
  exact congrArg a ((Fin.appendEquiv m n).apply_symm_apply r)

/--
id: F6955
from: [I0822, F6588, F6954]
keywords: [histogram source, signed source, model source, physical raw grid]

The three native arrays are the input vectors at their exact widths.
-/
theorem same (h : Grid 26) (x : Q4Raw.Raw) (m : Grid 32) :
    vectors (data h x m)=⟨h,signed x,m⟩ := by
  unfold vectors data
  rw [flat h (⟨0,0⟩ : Posted 18 8),flat m (⟨0,0⟩ : Posted 30 2)]

def points (p : Start) (y : Out) : Public :=
  ⟨Fin.append p.h.low y.high.1,y.u.1,Fin.append p.m.low y.high.2,
   project p.h.values y.high.1,y.v,project p.m.values y.high.2⟩
def low (p : Start) (d : Data) :=
  p.h.values=trueLow (hist p d) ∧ p.m.values=trueLow (model p d)
def both (p : Start) (d : Data) (a : Split) :=
  openAt (hist p d) a.1 ∧ openAt (model p d) a.2
def he (p : Start) (d : Data) (a : Split) :=
  project p.h.values a.1-project (src (hist p d)) (Fin.append p.h.low a.1)
def te (d : Data) (u : Q4Ordinary.Out 30) (v : E) :=
  v-project (vector (source d.x)) u.1
def me (p : Start) (d : Data) (a : Split) :=
  project p.m.values a.2-project (src (model p d)) (Fin.append p.m.low a.2)

/--
id: F6956
from: [I0822, F6587, F6955]
keywords: [one scalar obligation, three evaluation errors, public equality, Akita row]

For all field values the one native equality is exactly the
quadratic error test on the three arrays in the committed order.
-/
theorem row (p : Start) (d : Data) (y : Out) :
    native (points p y) (vectors d) y.z ↔
    he p d y.high+y.z*(te d y.u y.v+y.z*me p d y.high)=0 := by
  change mix y.z (project (src (hist p d)) (Fin.append p.h.low y.high.1))
    (project (vector (source d.x)) y.u.1)
    (project (src (model p d)) (Fin.append p.m.low y.high.2)) =
    mix y.z (project p.h.values y.high.1) y.v (project p.m.values y.high.2) ↔ _
  unfold mix he te me
  constructor <;> intro h <;> linear_combination -h

end
end Akita.Q4OpenView
