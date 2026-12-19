import Akita.Q4DoubleCut

/-! I0808. The scalar row (202) in the evaluation basis of
the three application vectors. -/
namespace Akita.Q4RootRow
open Q4Field Q4Low Q4High Q4Signed EntryPrices Suffix RowCheck
open scoped Q4Field
noncomputable section
abbrev Grid (n : ℕ) := Row n → Base
structure Sources where
  hist : Grid 26
  trace : Grid 30
  model : Grid 32
structure Public where
  hist : V E 26
  trace : V E 30
  model : V E 32
  h : E
  t : E
  m : E

def mix (z h t m : E) := h+z*t+z^2*m
def native (s : Public) (a : Sources) (z : E) :=
  mix z (project (inc ∘ a.hist) s.hist) (project (inc ∘ a.trace) s.trace)
    (project (inc ∘ a.model) s.model)=mix z s.h s.t s.m

variable {Ω : Type*} {k : ℕ} {a : Ω → Q4State.Candidate k} (q : Queries a) (w : Ω)
def submitted : Public where
  hist := Fin.append (q.hist w).low (q.high.get w).1
  trace := q.trace.x w
  model := Fin.append (q.model w).low (q.high.get w).2
  h := project (q.hist w).values (q.high.get w).1
  t := q.trace.val w
  m := project (q.model w).values (q.high.get w).2

def grid {i j : ℕ} (u : Query i j) : Grid (i+j) := fun r =>
  let t := (Fin.appendEquiv i j).symm r
  u.src t.2 t.1
def signed (x : Q4Raw.Raw) : Grid 30 := fun r =>
  let t := addr.symm r
  x t.1 t.2.1 t.2.2
def decoded : Sources :=
  ⟨grid (q.hist w),signed (a w).x,grid (q.model w)⟩

/--
id: F6587
from: [I0808, F6220, F6229, F6559, O0419]
keywords: [Akita row 202, order, evaluation basis, signed trace, direct scalar]

At the specified points the native equation is exactly the
single row of the second application segment. This equality
requires no three separate evaluation guarantees.
-/
theorem align (z : E) :
    native (submitted q w) (decoded q w) z ↔ Q4AtOpen.row q w z := by
  change mix z
    (project (src (q.hist w)) (Fin.append (q.hist w).low (q.high.get w).1))
    (project (raw (a:=a) w) (q.trace.x w))
    (project (src (q.model w)) (Fin.append (q.model w).low (q.high.get w).2)) =
    mix z (project (q.hist w).values (q.high.get w).1) (q.trace.val w)
      (project (q.model w).values (q.high.get w).2) ↔ _
  simp only [Q4AtOpen.row,Q4AtOpen.histError,Q4AtOpen.traceError,Q4AtOpen.modelError,mix]
  constructor <;> intro h <;> linear_combination -h

/--
id: F6588
from: [I0808, F6229, F6587]
keywords: [decoded data, trace grid, fixed early vector, bijective address]

The full 30-coordinate trace in the row determines every early
raw entry, without a canonical decomposition or small digit bound.
-/
theorem injective : Function.Injective signed := by
  intro x y h
  funext i j l
  have t := congrFun h (addr (i,j,l))
  simpa only [signed,Equiv.symm_apply_apply] using t

end
end Akita.Q4RootRow
