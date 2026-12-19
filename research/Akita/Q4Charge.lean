import Akita.Q4Remit

/-! I0806. Reader calls as actual changes to the scalar and
coefficient. Each term evaluates as public change minus signed read. -/
namespace Akita.Q4Charge
open Finset Q4Remit Q4Linear Q4Low Q4Raw Q4Field Q4Packing Q4Direct
open scoped Q4Field
noncomputable section

def publicTerm (g : E) : Entry := (g,0)
def signed (a : Coef) : Entry := (0,a)
def word (r : Rank) : Entry := (-(32768*(∑ i, r.t i)*(∑ j, r.c j)),rank r)
def unsigned (u : Q4Grid.Grid) : Entry := (-Q4Grid.cost u,Q4Grid.grid u)

variable (x : Raw)

/--
id: F6483
from: [I0806, F6246, F6482]
keywords: [signed terminal, merge calls, scalar charge, physical addition]

Add the scalar changes and the coefficient changes separately.
-/
theorem plus (u v : Entry) : part x (u+v)=part x u+part x v := by
  simp only [part,Q4Payable.due,Prod.fst_add,Prod.snd_add,Q4Linear.append]
  ring

/--
id: F6484
from: [I0806, F6247, F6483]
keywords: [batch, sum of entries, arbitrary overlaps, additive terminal]

An entire batch can be checked as individual terms.
-/
theorem batch {I : Type} (s : Finset I) (p : I → Entry) :
    part x (∑ i ∈ s, p i)=∑ i ∈ s, part x (p i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [part,Q4Payable.due,pay]
  | @insert i s h a => rw [sum_insert h,sum_insert h,plus,a]

/--
id: F6485
from: [I0806, F6344, F6483]
keywords: [actual calls, public scalar, signed coefficient, sign convention]

The goal enters positively and the coefficient negatively.
-/
theorem scalar (g : E) (a : Coef) :
    part x (publicTerm g)=g ∧ part x (signed a)= -pay (source x) a := by
  simp [part,Q4Payable.due,publicTerm,signed,pay]

/--
id: F6486
from: [I0806, F6245, F6465]
keywords: [rank, signed bias, unsigned word, physical read]

A call to word subtracts the unsigned inner product, at
every plane including a reused plane.
-/
theorem rankRead (r : Rank) :
    part x (word r)= -(∑ i, ∑ j, r.t i*r.c j*atWord x r.p.val i j) := by
  rw [word,part,Q4Payable.due]
  simp only [biased,show (idx r.p.val : Plane)=r.p from
    Fin.ext (Nat.mod_eq_of_lt r.p.isLt)]
  rw [← Q4Linear.bias]
  ring

/--
id: F6487
from: [I0806, F6249, F6375, F6465]
keywords: [flat grid, repeated chunk, unsigned charge, batch of planes]

The unsigned grid also subtracts every low word at its
actual coefficient, without any unverified shortness.
-/
theorem gridRead {n : ℕ} (p : Fin n → Plane) (t : Pos → E) (l : Lane → E)
    (v : Fin n → E) :
    part x (unsigned (Q4Axes.flat p t l v))=
      -(∑ j, ∑ i, ∑ k, t i*l k*v j*atWord x (p j).val i k) := by
  simp only [part,Q4Payable.due,unsigned]
  rw [show ∀ a b : E, -a-b= -(a+b) from fun a b => by ring, Q4Grid.mass,Q4Axes.uniform,Q4Axes.uniform]
  have e (j) : idx (p j).val=p j := Fin.ext (Nat.mod_eq_of_lt (p j).isLt)
  simp only [mask,Q4Grid.constant,mul_one,mul_sum,← sum_add_distrib,biased,e]
  refine congrArg Neg.neg ?_
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring

end
end Akita.Q4Charge
