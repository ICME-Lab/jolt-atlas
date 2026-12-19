import Akita.Q4FreePlanes

/-! I0810. The jump, high-bank and direction charges outside
the cubic. Reuse the transposed 32 entries for its endpoint. -/
namespace Akita.Q4StageExtra
open Q4Field Q4Bank Q4Pairing Q4State Q4Payable Q4Raw Q4Remit
  Q4Charge Q4Sheet Q4ReadPlanes Q4Bill Finset
open scoped Q4Field
noncomputable section

/--
id: F6638
from: [I0810, F6152, F6619]
keywords: [high bank, public mode, biased word, wide decomposition]

The bank extension uses only an unsigned read at a fixed address
in the active case. No consistency of the denominator is needed.
-/
theorem high (m : Q4Choice.Mode) (i : Channel) :
    Fits (fun x => (Q4Bank.ext x m i:E)) := by
  cases m with
  | none => simp only [Q4Bank.ext];exact basic.1 _
  | some v =>
    unfold Q4Bank.ext
    by_cases h : 20<v.p.k
    · simp only [if_pos h,Int.cast_mul,hi]
      exact ((Q4Affine.reads _ _ _).2.2.1.times _).1
    simp only [if_neg h]
    exact basic.1 _

variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Q4Pairing.Prices)
  (c : Seed) (p : Q4Prefix.Probe) (rho : E)

/--
id: F6639
from: [I0810, F6172, F6182, F6620, F6638]
keywords: [direction price, high-bank term, jump adjustment, independent scalar]

In the extra channel contribution, every product contains
at most one height read or one bank read.
-/
theorem pair (u : Place) (i : Channel) :
    Fits (fun x => pay (vary a x) d r c p u i rho) := by
  have h : Fits (fun x => (H (vary a x) u i:E)) :=
    (Q4Affine.channel a.δ u.1.val u.2.val i 0).1
  unfold pay
  exact (((((basic.1 _).minus (h.times _).1).times _).1).minus
    (basic.1 _)).plus ((high (d u) i).times _).1

def extra (x : Raw) := ∑ u, Q4RowFold.extra (vary a x) d r c p rho u

/--
id: F6640
from: [I0810, F6348, F6639]
keywords: [73 stages, posted values, public offsets, corrections]

All jump and extension payments across the live rectangle are
affine in the same table including when a public mode is absent.
-/
theorem extras : Fits (extra a d r c p rho) := by
  unfold extra Q4RowFold.extra
  exact Q4Payable.total univ _ fun u =>
    (basic.1 _).plus (Q4Payable.total univ _ (pair a d r c p rho u))

variable {Ω : Type*} {I : Type} [Fintype I] (s : Lane k Ω I) (w : Ω)
def rest :=
  (s.b.pr.rho.get w*s.b.pr.y w-s.b.pr.goal w)-eta s w*s.b.pr.state w+s.r.v.g w
def side :=
  extra (s.b.r.a w) (s.b.pr.d w) (s.b.pr.r w) (s.b.pr.c.get w)
    (Q4Implicit.p s.b.pr w) (s.b.pr.rho.get w)
def bankPrice := Q4FreePlanes.sum (s.b.r.a w) (s.b.pr.d w) (Q4WordBook.rates s.b w) 2849 10
def posted : Entry :=
  publicTerm (Q4Unpack.value (s.r.v.r.get w) (s.r.v.u w))+
    Q4RowPrice.calls (s.r.v.x w) (s.r.v.r.get w) (s.b.r.a w)
      (Q4WordBook.rates s.b w) (Q4Implicit.p s.b.pr w)
def dueRow : Entry := publicTerm (rest s w)+Q4Affine.sample (side s w)-
    Q4Affine.sample (bankPrice s w)+posted s w

/--
id: F6641
from: [I0810, F6483, F6485, F6501, F6617, F6637, F6640]
keywords: [row producer, signed correction, direction terminal, bank intervals]

The 32 transposed entries plus the public constants and extra
reads supply the entire row term of the previous subtotal.
-/
theorem price (l : Q4FreePlanes.Layout (s.b.r.a w) (s.b.pr.d w) (s.b.r.b.z w))
    (pad : Q4FreePlanes.padding (s.b.r.a w) (s.b.pr.d w) (s.b.r.b.z w) 2849 10)
    (pr : s.b.pr.r w=Q4Wide.reads (Q4WordBook.rates s.b w))
    (u : Q4Return.placed s.b.pr (eta s) (later s) s.r w) :
    row w s=part (s.b.r.a w).x (dueRow s w) := by
  have e : Fits (side s w) := extras _ _ _ _ _ _
  have v := u.1.1
  unfold Q4Return.data at v
  rw [pr] at v
  have claim : part (s.b.r.a w).x (posted s w)=
      AffineBatch.form (Q4Cubic.errors s.r.v w) (s.r.v.r.get w) :=
    Q4RowPrice.errors _ _ _ _ _ _ _ _ _ _ v _
  have b : Q4Remit.bank s.b w=part (s.b.r.a w).x (Q4Affine.sample (bankPrice s w)) :=
    Q4FreePlanes.region _ _ _ _ _ _ l pad
  have sub (x : Raw) (j k : Entry) : part x (j-k)=part x j-part x k :=
    eq_sub_of_add_eq (by rw [← Q4Charge.plus,sub_add_cancel])
  rw [row,b,dueRow,Q4Charge.plus,claim,sub,Q4Charge.plus,
      (Q4Charge.scalar _ _ 0).1,(Q4Affine.recover _).2.mp e]
  unfold rest side extra
  change _= _ + (∑ u, Q4RowFold.extra (s.b.r.a w) _ _ _ _ _ u) - _ + _
  ring

end
end Akita.Q4StageExtra
