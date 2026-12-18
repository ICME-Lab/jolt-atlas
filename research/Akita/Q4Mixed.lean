import Akita.Q4Twist

/-! I0791. One product table carries an unrelated square and a
second product per cell. The terminal residual needs the middle
coefficient only, even for adversarially chosen outer values. -/
namespace Akita.Q4Mixed
open Finset RowCheck Suffix Q4Tape Q4Scatter
noncomputable section
variable {F : Type} [Field F] {Ω : Type*} {n : ℕ}

structure Input (F : Type) (n : ℕ) where
  y : Row n → F
  a : Row n → F
  p : Row n → F
  q : Row n → F

def middle (i : Input F n) := ∑ j, (i.p j*i.q j+i.a j*(i.y j)^2)
def first (i : Input F n) (z : F) (j : Row n) := i.y j+z*i.p j
def second (i : Input F n) (z : F) (j : Row n) := i.q j+z*(i.a j*i.y j)

section
variable {I J : Type} [Fintype I] [Fintype J]

def pair (e : I → Row n) (f : J → Row n) (y a : I → F) (p q : J → F) :
    Input F n := ⟨fill univ e y,fill univ e a,fill univ f p,fill univ f q⟩

/--
id: F6085
from: [I0791, F6051, F6052, F6053, F5489]
keywords: [mixed products, unrelated layouts, square, overlap, padding]

Only the two maps separately require injectivity. At an address
carrying both terms there is no requirement on which indices coincide.
-/
theorem split (e : I → Row n) (f : J → Row n) (y a : I → F) (p q : J → F)
    (he : Function.Injective e) (hf : Function.Injective f) :
    middle (pair e f y a p q)= (∑ j, p j*q j)+∑ i, a i*(y i)^2 := by
  simp only [middle,pair,sum_add_distrib]
  rw [Q4Scatter.product _ _ _ _ hf.injOn]
  apply congrArg ((∑ j, p j*q j) + ·)
  rw [linear]
  exact sum_congr rfl fun i h => by rw [atSite _ _ _ he.injOn h]

end

structure Tape (Ω : Type*) (F : Type) [Field F] (n : ℕ) where
  z : Draw Ω F
  data : Ω → Input F n
  v : Ω → Fin 3 → F
  od : Fixed z data
  ov : Fixed z v
  m : Q4Merge.End Ω F n
  old : Ω → F

variable (r : Tape Ω F n)
def l (w : Ω) := first (r.data w) (r.z.get w)
def h (w : Ω) := second (r.data w) (r.z.get w)
def g (w : Ω) := r.v w 0+r.z.get w*(r.v w 1+r.z.get w*r.v w 2)
def Packet := Q4Merge.Packet r.m (l r) (h r) (g r) r.old
def passed (w : Ω) :=
  r.m.t w=r.m.u w*r.m.v w ∧ Q4Merge.folded r.m (l r) (h r) r.old w=0

variable [Fintype F] [DecidableEq F] [Fintype Ω] {P : Ω → Prop}

/--
id: F6086
from: [I0791, F5490, F5891]
keywords: [middle message, quadratic test, nuisance coefficients, online transcript]

All three claims precede z. Neither of the outer values has to
be correct to price acceptance of an incorrect middle claim.
-/
theorem coefficient :
    Cost (Q F) 2 (fun w => g r w=∑ j, l r w j*h r w j)
      (fun w => r.v w 1=middle (r.data w)) := by
  apply exchange r.z
  intro w u hit
  by_cases e : r.v w 1=middle (r.data w)
  · have empty : u=∅ := eq_empty_of_forall_notMem fun a ha =>
      (hit a ha).2 (by rw [r.ov,r.od]; exact e)
    simp [bound,empty]
  apply RotaryMixed.risk univ (r.data w).y (r.data w).p (r.data w).q (r.data w).a
    (r.v w 0) (r.v w 1) (r.v w 2) e
  intro a ha
  have x := (hit a ha).1
  simp only [g,l,h,r.z.read,r.od w a,r.ov w a,first,second] at x
  rw [← x]
  ring

/--
id: F6087
from: [I0791, F6057, F6086]
keywords: [quadratic reduction, mixed product, accumulated residual, same tape]

The initial residual includes the claimed linear coefficient with
its reader sign. It survives together with the true coefficient.
-/
theorem cost (run : Packet r) (ok : ∀ w, P w → passed r w) :
    Cost (Q F) (1+n*2+2) P (fun w => r.old w=0 ∧ r.v w 1=middle (r.data w)) :=
  (Q4Merge.product r.m (l r) (h r) (g r) r.old run ok).chain
    ((coefficient r).map fun _ e bad => ⟨e.2,fun v => bad ⟨e.1,v⟩⟩)

end
end Akita.Q4Mixed
