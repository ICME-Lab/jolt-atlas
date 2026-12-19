import Akita.Q4CubicPay

/-! I0810. One public linear payment for the late lookup fold.
The history weights used at the head are determined by this fold. -/
namespace Akita.Q4LookupPay
open Q4Field Q4Raw Q4Payable Q4CubicPay Q4HistoryPay Q4Bags Q4Overlay Finset
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096

def five (t : Fin 7 → E) (f : Slab → E) := ∑ j, t (Fin.castAdd 2 j)*f j

/--
id: F6678
from: [I0810, F6190, F6669, F6675]
keywords: [five fraction leaves, last two tags, quadratic sign, scalar fold]

The last tag multiplies both the polynomial residual and
the compensation, with no factor on the column slot.
-/
theorem partition (t : Fin 7 → E) (f : Slab → E) (k y z u : E) :
    AffineBatch.form (Fin.append f (![k,y] : Fin 2 → E)) t+t 6*z^2*u=
      five t f+t 5*k+t 6*(y+z^2*u) := by
  change (∑ i : Fin (5+2), t i*Fin.append f (![k,y] : Fin 2 → E) i)+_= _
  rw [Fin.sum_univ_add]
  simp only [Fin.append_left,Fin.append_right,Fin.sum_univ_two]
  change five t f+(t 5*k+t 6*y)+_=_
  ring

variable {Ω : Type*} {n : ℕ} {I : Type} [Fintype I] (s : Q4Bill.Lane n Ω I) (w : Ω)
def cost (j : Slab) := Q4ProjectPay.amount (s.b.r.a w) (s.b.r.p w) (s.b.r.q.get w)
  (s.b.r.b.a.z.get w) (s.b.r.b.a.p.get w) (Q4Carry.theta (s.b.r.b.a.x w))
  (slopes s w) s.b.col w j
def priceAt (x : Raw) :=
  let t := s.b.col.x.get w
  five t (fun j => cost s w j x)+t 5*column s w x+t 6*paid s w x
def history := (s.b.m.v w).key=price (all s.b.col w)

omit [Fintype I] in
/--
id: F6679
from: [I0810, F6673, F6674]
keywords: [actual late leaf, low match, projection price, same trial]

Reconstruct the exact projected error of every terminal
with only the authenticated low values and definitions.
-/
theorem recover (l : Q4Body.Links s.b w) (e : Q4End.hist s w)
    (h : Q4Signed.Low s.q w) (j : Slab) :
    Fits (cost s w j) ∧ Q4Late.leaf s.b.r.b s.b.col w j=
      cost s w j (s.b.r.a w).x+push s.b.col w j (scores (s.b.r.a w)) := by
  simp only [Q4Late.leaf,Q4Log.mix,terms,low s w e h,cost]
  exact Q4ProjectPay.atSlab _ _ _ _ _ _ _ _ _ _ _ _ l.auth.2

omit [Fintype I] in
/--
id: F6680
from: [I0810, F6676, F6679]
keywords: [lookup charge, signed scalar, affine projection]

The affine part of the seven-tag lookup charge is defined on
all raw arrays, using the same fixed low messages.
-/
theorem payable (l : Q4Body.Links s.b w) (e : Q4End.hist s w)
    (h : Q4Signed.Low s.q w) : Fits (priceAt s w) := by
  obtain ⟨a,b⟩ := Q4CubicPay.affine s w
  let t := s.b.col.x.get w
  have c : Fits (fun x => five t (fun j => cost s w j x)) :=
    Q4Payable.total univ _ fun j => (((recover s w l e h j).1).times (t (Fin.castAdd 2 j))).1
  exact (c.plus (a.times _).1).plus (b.times _).1

omit [Fintype I] in
/--
id: F6681
from: [I0810, F6617, F6669, F6677, F6678, F6679, F6680]
keywords: [causal cancellation, signed amount, lookup payment, late fold]

The late charge plus the causal amount equals the signed
functional on the exact same unconstrained array.
-/
theorem matchAt (l : Q4Body.Links s.b w) (e : Q4End.hist s w)
    (h : Q4Signed.Low s.q w) (u : history s w) :
    Q4Bill.lookup s w+causal (s.b.r.a w) (s.b.m.v w)=
      Q4Remit.part (s.b.r.a w).x (Q4Affine.sample (priceAt s w)) := by
  obtain ⟨a,b⟩ := atEnd s w l e h
  have v := Q4HistoryPay.total (s.b.r.a w) s.b.col w (s.b.m.v w) u
  rw [Q4Bill.lookup,Q4Bill.eta,Q4Late.errors,partition,a,b,
    (Q4Affine.recover _).2.mp (payable s w l e h)]
  simp only [priceAt,five,fun j => (recover s w l e h j).2,mul_add,sum_add_distrib]
  linear_combination v

end
end Akita.Q4LookupPay
