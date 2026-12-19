import Akita.Q4Unpack

/-! I0806. The time by stage address and the physical location
of the transpose in four groups of 128 lanes. -/
namespace Akita.Q4SheetPrice
open Q4Field Q4Cubic Q4Linear Q4Scatter Q4Formula Q4Sheet Q4Packing
  Q4Unpack Q4Remit Q4Bits Finset RowCheck
open scoped Q4Field
noncomputable section

def time (q : Point) (i : Pos) := wt (head 10 7 q) i.val
def layer (q : Point) (s : Stage) := wt (Q4Bits.tail 10 7 q) s.val
def weight (q : Point) (u : Place) := time q u.2*layer q u.1
abbrev Strip := Fin 14
def digit : Strip × Chunk ≃ Digit := finProdFinEquiv
def column (u : Chunk × Stage) : Lane := ⟨128*u.1.val+u.2.val,by omega⟩
def plane (j : Strip) : Plane := ⟨2014+j.val,by omega⟩

variable (q : Point) (w : Words) (x : Q4Raw.Raw)
def lane (j : Strip) :=
  fill univ column (fun u => layer q u.2*tags w (digit (j,u.1)))
def rank (j : Strip) : Rank := ⟨plane j,time q,lane q w j⟩
def headers := ∑ j, Q4Charge.word (rank q w j)

/--
id: F6489
from: [I0806, F6143, F6160]
keywords: [17 coordinates, little endian, time and stage, row point]

The ten fastest bits select time. The high seven select stage.
-/
theorem eq (u : Place) :
    eqWeight q (Q4Stage.position u)=weight q u :=
  Q4Bits.cut (n:=10) (m:=7) q u.1.val u.2.val u.2.isLt

/--
id: F6490
from: [I0806, F6015, F6110, F6488]
keywords: [14 planes, stage lane, four chunks, header layout]

Placing the transposed weights on four groups of 128 lanes
selects exactly the words read by the integer header.
-/
theorem entry (s : Stage) (i : Pos) (j : Strip) (b : Chunk) :
    Q4Direct.atWord x (plane j).val i (column (b,s))=
    (get x (s,i) (digit (j,b)).val:E) := by
  have v := congrArg inc (Q4Raw.rep x (plane j).val i.val (column (b,s)).val).1
  rw [map_intCast] at v
  rw [Q4Direct.atWord,← v,Q4Sheet.get]
  have a : (digit (j,b)).val=b.val+4*j.val := rfl
  have e : (plane j).val=2014+(digit (j,b)).val%56/4 := by
    simp only [plane,a]
    omega
  have f : (column (b,s)).val=128*((digit (j,b)).val%4)+s.val := by
    simp only [column,a]
    omega
  rw [e,f]

/--
id: F6491
from: [I0806, F6052, F6486, F6490]
keywords: [one header plane, inactive lanes, unsigned contribution, stage]

Unused lanes disappear because their price vanishes. No
constraint is imposed on their signed contents by this call.
-/
theorem strip (j : Strip) :
    part x (Q4Charge.word (rank q w j))=
      -(∑ i, ∑ b, ∑ s, weight q (s,i)*
        (tags w (digit (j,b))*(get x (s,i) (digit (j,b)).val:E))) := by
  rw [Q4Charge.rankRead]
  refine congrArg Neg.neg (sum_congr rfl fun i _ => ?_)
  simp only [rank,lane,mul_assoc,← mul_sum]
  rw [linear,Fintype.sum_prod_type,mul_sum]
  refine sum_congr rfl fun b _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun s _ => by rw [entry,weight]; ring

/--
id: F6492
from: [I0806, F6484, F6488, F6489, F6491]
keywords: [header debit, actual ranks, 53 words, same evaluation point]

All fourteen unsigned calls implement the transpose at
the terminal row point, including their public bias.
-/
theorem price :
    part x (headers q w)= -(∑ u : Place, weight q u*sheet w (get x u)) := by
  rw [headers,Q4Charge.batch]
  simp only [strip,Fintype.sum_prod_type,sheet,mul_sum,sum_neg_distrib]
  refine congrArg Neg.neg ?_
  rw [sum_comm,sum_comm (s:=univ) (t:=univ) (f:=fun (s : Stage) (i : Pos) =>
    ∑ j, weight q (s,i)*(tags w j*(get x (s,i) j.val:E)))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun (s : Stage) (j : Digit) =>
    weight q (s,i)*(tags w j*(get x (s,i) j.val:E))),← Equiv.sum_comp digit,
    Fintype.sum_prod_type]

end
end Akita.Q4SheetPrice
