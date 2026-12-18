import Akita.Q4ListFault

/-! I0790. The fixed score and moment residuals of each real
entry, including arbitrary advice before the argument. -/
namespace Akita.Q4ListValues
open Q4List Q4ListFault Q4Scatter Q4Packing Q4Field Q4State Q4Screen
  HeadCover Finset
open scoped Q4Field
noncomputable section
abbrev Seed := Tags Lane Pos E
variable {k : ℕ} (a : Candidate k) (u : List Item)

def S (t : Pos) : E := (page a t).header.step
def N (t : Pos) : E := (page a t).header.norm
def H (t : Pos) : E := (page a t).header.error
def actualN (t : Pos) : E := HeadCover.sq (page a t).q
def actualH (t : Pos) : E :=
  HeadCover.sq (diff 1 (page a t).header.step (out a t) (page a t).q)
def dn (t : Pos) := actualN a t-N a t
def de (t : Pos) := actualH a t-H a t-S a t^2*dn a t
def ds (i : Item) : E :=
  (HeadCover.dot (a.m.model.embedding i.2) (out a i.1):E)-(page a i.1).raw i.2
def problem : Discrepancy Lane Pos E where
  score i j := fill (entries a) (seat u) (ds a) (i,j)
  err t := if t ∈ active a then de a t else 0
  norm t := if t ∈ active a then dn a t else 0

/--
id: F6065
from: [I0790, F5917]
keywords: [integer congruence, extension field, base field, retraction]

A zero discrepancy in the extension between integers descends to
the exact modular equality required by the semantic lemmas.
-/
theorem base {x y : ℤ} (e : (x:E)-(y:E)=0) : (x:Base)=(y:Base) := by
  apply constants.1
  rw [map_intCast,map_intCast]
  exact sub_eq_zero.mp e

/--
id: F6066
from: [I0790, F6051, F6059, F6061, F6065]
keywords: [screen, exact scores, adjusted error, coarse norm, modular projection]

First remove the norm discrepancy from the adjusted error. For
each score use the physical counter to isolate its own discrepancy.
-/
theorem discharge (ord : Ordered a u) (ok : Exact (problem a u)) :
    Moments a ∧ Scores a := by
  constructor
  · intro t ht
    have n : dn a t=0 := by simpa only [problem,if_pos ht] using ok.2.2 t
    have h : de a t=0 := by simpa only [problem,if_pos ht] using ok.2.1 t
    rw [de,n,mul_zero,sub_zero] at h
    exact ⟨base n,base h⟩
  intro t ht i hi
  let j : Item := ⟨t,i⟩
  have s := ok.1 (seat u j).1 (seat u j).2
  simp only [problem,Prod.mk.eta] at s
  have f := Q4List.separate (I:=Item) (s:=entries a) (u:=u) ord.keys ord.cap
  rw [atSite (entries a) (seat u) (ds a) f (i:=j)] at s
  · simp only [ds,j] at s
    exact (base s).symm
  · rw [entries,mem_sigma]
    exact ⟨ht,hi⟩

variable (x : Seed)
def tag (j : Item) := x.1.2 (seat u j).1*x.1.1 (seat u j).2

/--
id: F6067
from: [I0790, F6052, F6062, F6066]
keywords: [weighted tied scores, tag grid, transposition, all active pages]

Transpose the two independent counter coordinates back to the
sequence of scores in the actual request.
-/
theorem scores :
    Q4Bilinear.mix (problem a u).score x.1=
      ∑ t ∈ active a, ∑ i ∈ (page a t).ids, tag u x ⟨t,i⟩*ds a ⟨t,i⟩ := by
  let w := fun s : Seat => x.1.2 s.1*x.1.1 s.2
  have e := linear (entries a) (seat u) (ds a) w
  rw [Fintype.sum_prod_type] at e
  unfold Q4Bilinear.mix
  calc
    _ = ∑ i, ∑ j, (problem a u).score i j*w (i,j) :=
      sum_congr rfl fun i _ => sum_congr rfl fun j _ => by simp only [w]; ring
    _ = ∑ z ∈ entries a, ds a z*w (seat u z) := e
    _ = _ := by
      rw [entries,sum_sigma]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_comm _ _

/--
id: F6068
from: [I0790, F6062, F6066]
keywords: [time vector, padded slots, coarse moments, common weights]

The two linear row tests use exactly the active predictions.
-/
theorem moments :
    AffineBatch.form (problem a u).err x.2=∑ t ∈ active a, x.2 t*de a t ∧
    AffineBatch.form (problem a u).norm x.2=∑ t ∈ active a, x.2 t*dn a t := by
  have eq {T : Type} [Fintype T] [DecidableEq T] (s : Finset T) (f g : T → E) :
      AffineBatch.form (fun t => if t ∈ s then f t else 0) g=∑ t ∈ s, g t*f t := by
    change (∑ t, g t*(if t ∈ s then f t else 0))=_
    simp only [mul_ite,mul_zero,← sum_filter,filter_mem_eq_inter,univ_inter]
  simp only [problem]
  exact ⟨eq (active a) (de a) x.2,eq (active a) (dn a) x.2⟩

end
end Akita.Q4ListValues
