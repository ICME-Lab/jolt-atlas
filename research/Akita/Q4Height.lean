import Akita.Q4Phases

/-! I0796. Dense and tiled height reads and their sparse public edits.
Both computations use field lifts prior to range recovery. -/
namespace Akita.Q4Height
open Q4Field Q4Packing Q4Linear Q4Low Q4Scatter Q4Sheet Finset
open Q4Raw (Raw Edits height idx)
open scoped Q4Field
noncomputable section

abbrev Five := Fin 5
abbrev H := Q4Raw.Channel
def channel : Five × Lane ≃ H := finProdFinEquiv
def plane (s : Stage) (i : Five) : Plane := ⟨5*s.val+i.val,by omega⟩
def cell (s : Stage) (p : Pos) (k : H) : Cell :=
  (plane s (channel.symm k).1,p,(channel.symm k).2)

variable (s : Stage) (x : Raw) (δ : Edits)
/--
id: F6259
from: [I0796, F6015, F6019, F6242]
keywords: [height, signed read, stage, five tiles, sparse edit]

The modular height at a physical cell equals its signed word
plus the public edit before imposing any integer bounds.
-/
theorem entry (p : Pos) (k : H) :
    (height x δ s.val p.val k:E)=source x (cell s p k)+(δ s.val p.val k:E) := by
  have e : idx (5*s.val+k.val/512)=plane s (channel.symm k).1 := by
    apply Fin.ext
    change (5*s.val+k.val/512)%2048=5*s.val+k.val/512
    omega
  have a : idx p.val=p := Fin.ext (Nat.mod_eq_of_lt p.isLt)
  have b : idx k.val=(channel.symm k).2 := rfl
  rw [height,Int.cast_add,source,cell,← e,← b]
  have h := congrArg inc (Q4Raw.rep x (5*s.val+k.val/512) p.val k.val).2
  rw [map_intCast,Q4Raw.signed,a] at h
  rw [h]

variable (t : Pos → E) (c : H → E)
def part (i : Five) : Rank := ⟨plane s i,t,fun k => c (channel (i,k))⟩
def dense : Coef := ∑ i, rank (part s t c i)
def correction := ∑ p, ∑ k, t p*c k*(δ s.val p.val k:E)
def total := ∑ p, ∑ k, t p*c k*(height x δ s.val p.val k:E)

/--
id: F6260
from: [I0796, F6242, F6247, F6259]
keywords: [dense height, active channels, total read, signed coefficient]

Five rank calls plus the public edit contribution cover exactly
the 2560-channel read at one stage.
-/
theorem read : correction s δ t c+pay (source x) (dense s t c)=total s x δ t c := by
  have q : pay (source x) (dense s t c)=∑ p, ∑ k, t p*c k*source x (cell s p k) := by
    rw [dense,collect]
    simp only [rank,scatter,Fintype.sum_prod_type]
    rw [sum_comm]
    refine sum_congr rfl fun p _ => ?_
    rw [← Equiv.sum_comp channel,Fintype.sum_prod_type]
    simp only [part,cell,Equiv.symm_apply_apply]
  rw [q,correction,total,← sum_add_distrib]
  refine sum_congr rfl fun p _ => ?_
  rw [← sum_add_distrib]
  exact sum_congr rfl fun k _ => by rw [entry,mul_add,add_comm]

variable {I : Type} [Fintype I]

/--
id: F6261
from: [I0796, F6052, F6260]
keywords: [public edit list, sparse correction, signed delta]

Computing the correction from the posted edits needs no dense
loop, even if the coefficient of a channel vanishes.
-/
theorem edits (e : I → Pos × H) (d : I → E)
    (ok : ∀ i : Pos × H, (δ s.val i.1.val i.2:E)=fill univ e d i) :
    correction s δ t c=∑ i, t (e i).1*c (e i).2*d i := by
  have g := Q4Scatter.linear univ e d (fun i => t i.1*c i.2)
  rw [Fintype.sum_prod_type] at g
  simp only [← ok] at g
  rw [correction]
  exact (sum_congr rfl fun p _ => sum_congr rfl fun k _ =>
    mul_comm (t p*c k) (δ s.val p.val k:E)).trans
    (g.trans (sum_congr rfl fun _ _ => mul_comm _ _))

variable (l : Lane → E) (w : Five → E)
def tiled : H → E := fun k => w (channel.symm k).1*l (channel.symm k).2
def strip : Q4Grid.Grid := ⟨t,l,5,plane s,fun i _ => w i⟩
def chunk : Chunk × Q4Linear.Channel ≃ Lane := finProdFinEquiv

omit [Fintype I] in
/--
id: F6262
from: [I0796, F6248, F6260]
keywords: [tiled height, four chunks, rank, five weights]

When the lane mask is shared, all five rank calls have the
same effect as a single grid with four equal tags per plane.
-/
theorem tiles (v : Coef) :
    pay v (Q4Grid.grid (strip s t l w))=pay v (dense s t (tiled l w)) := by
  rw [Q4Grid.grid,scatter,dense,collect]
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type,rank,scatter]
  simp only [Fintype.sum_prod_type]
  rw [sum_comm]
  refine sum_congr rfl fun p _ => ?_
  rw [← Equiv.sum_comp chunk,Fintype.sum_prod_type]
  refine sum_congr rfl fun b _ => sum_congr rfl fun k _ => ?_
  have h : chunk (b,k)=loc b k := Fin.ext (by
    change k.val+128*b.val=128*b.val+k.val
    omega)
  simp only [Q4Grid.cell,Q4Grid.value,strip,part,tiled,Equiv.symm_apply_apply,h]
  ring

end
end Akita.Q4Height
