import Akita.Q4Route

/-! I0794. Correct the logical weights after opening the signed
four-segment source in column, row, tile order. -/
namespace Akita.Q4Patch
open Q4Field Q4Matrix Q4Scatter RowCheck Suffix EntryPrices Finset
open Q4Bits (wt)
open scoped Q4Field
noncomputable section

abbrev Raw := Seg → Row 30 → Base
abbrev Edits := Fin 54 → Fin (2^32) × ℤ
def part (n : ℕ) : Seg := ⟨n/1073741824%4,by omega⟩
def bind (A : Type) : (V A 21 × V A 9) ≃ V A 30 :=
  (Equiv.prodCongr (Fin.appendEquiv 9 12).symm (Equiv.refl _)).trans
    ((Equiv.prodAssoc _ _ _).trans
      ((Equiv.prodCongr (Equiv.refl _) ((Equiv.prodComm _ _).trans
        (Fin.appendEquiv 9 12))).trans (Fin.appendEquiv 9 21)))
def coords (x : RowPt) (y : ColPt) := bind E (y,x)
def original (m : Raw) (t : Seg) := inc ∘ m t
def load (u : Edits) (t : Seg) (i : Fin 54) :=
  if t=part (u i).1.val then ((u i).2:E) else 0
def shift (u : Edits) (t : Seg) :=
  fill univ (fun i => bits 30 (u i).1.val) (load u t)
def logical (m : Raw) (u : Edits) : Matrix := fun k r =>
  original m k.1 (bind Bool (k.2,r))+shift u k.1 (bind Bool (k.2,r))
def change (u : Edits) (x : RowPt) (y : ColPt) (t : Seg) :=
  ∑ i, load u t i * wt x ((u i).1.val/512%512) *
    wt (Q4Bits.head 9 12 y) ((u i).1.val%512) *
    wt (Q4Bits.tail 9 12 y) ((u i).1.val/262144%4096)

/--
id: F6216
from: [I0794, F1484, F6160]
keywords: [weight order, column before row, upper tiles, point permutation]

The point passed to the weight commitment permutes the middle
nine coordinates relative to the two contraction steps.
-/
theorem order (x : RowPt) (y : ColPt) (i : Row 21) (r : Row 9) :
    eqWeight (coords x y) (bind Bool (i,r))=eqWeight x r*eqWeight y i := by
  obtain ⟨⟨a,b⟩,rfl⟩ := (Fin.appendEquiv 9 12).surjective y
  obtain ⟨⟨j,k⟩,rfl⟩ := (Fin.appendEquiv 9 12).surjective i
  have split {n m} (u : V E n) (v : V E m) (l : Row n) (h : Row m) :
      eqWeight (Fin.append u v) (Fin.append l h)=eqWeight u l*eqWeight v h := by
    unfold eqWeight
    rw [Fin.prod_univ_add]
    simp only [Fin.append_left,Fin.append_right]
  simp only [coords,bind,Equiv.trans_apply,Equiv.prodCongr_apply,Equiv.prodAssoc_apply]
  change eqWeight (Fin.append a (Fin.append x b)) (Fin.append j (Fin.append r k))=
    eqWeight x r*eqWeight (Fin.append a b) (Fin.append j k)
  rw [split,split,split]
  ring

/--
id: F6217
from: [I0794, F6160, F6216, O0417]
keywords: [unsigned 32-bit index, tile, Up corrections, four segments]

Partition all 32 address bits including both endpoints. The
high two bits select the segment, outside this low evaluation.
-/
theorem address (x : RowPt) (y : ColPt) (i : Fin (2^32)) :
    (part i.val).val=i.val/262144/4096 ∧
    wt (coords x y) i.val=
      wt x (i.val/512%512)*wt (Q4Bits.head 9 12 y) (i.val%512)*
        wt (Q4Bits.tail 9 12 y) (i.val/262144%4096) := by
  let a := Q4Bits.head 9 12 y
  let b := Q4Bits.tail 9 12 y
  have eq : coords x y=Fin.append a (Fin.append x b) := rfl
  constructor
  · unfold part
    dsimp
    have iv := i.isLt
    norm_num at iv
    omega
  have h := Q4Bits.cut (n:=9) (m:=21) (coords x y) (i.val/512) (i.val%512)
    (by norm_num; omega)
  rw [show 2^9*(i.val/512)+i.val%512=i.val by norm_num; omega] at h
  have k := Q4Bits.cut (n:=9) (m:=12) (Fin.append x b) (i.val/262144) (i.val/512%512)
    (by norm_num; omega)
  rw [show 2^9*(i.val/262144)+i.val/512%512=i.val/512 by norm_num; omega] at k
  have low {n m} (u : V E n) (v : V E m) :
      Q4Bits.head n m (Fin.append u v)=u := funext fun _ => Fin.append_left _ _ _
  have high {n m} (u : V E n) (v : V E m) :
      Q4Bits.tail n m (Fin.append u v)=v := funext fun _ => Fin.append_right _ _ _
  have same : bits 12 (i.val/262144)=bits 12 (i.val/262144%4096) := by
    funext j
    change (i.val/262144).testBit j.val=((i.val/262144)%2^12).testBit j.val
    rw [Nat.testBit_mod_two_pow,decide_eq_true j.isLt,Bool.true_and]
  rw [eq,low,high] at h
  rw [low,high] at k
  have v : wt b (i.val/262144)=wt b (i.val/262144%4096) := congrArg (eqWeight b) same
  rw [eq,h,k,v]
  dsimp only [a,b]
  ring

/--
id: F6218
from: [I0794, F6054, F6217]
keywords: [linear corrections, possible repeated edits, same coordinates]

All 54 corrections are applied independently to the physical
projection. Even corrections at a repeated address add linearly.
-/
theorem patches (u : Edits) (x : RowPt) (y : ColPt) (t : Seg) :
    project (shift u t) (coords x y)=change u x y t := by
  rw [shift,atPoint,change]
  apply sum_congr rfl
  intro i _
  rw [← Q4Bits.wt,(address x y (u i).1).2]
  ring

/--
id: F6219
from: [I0794, F6216, F6218, F6207]
keywords: [physical projection, signed bytes, logical table, sparse edits]

A genuine low opening of each segment supplies precisely the
value in the column polynomial after the public correction.
-/
theorem corrected (m : Raw) (u : Edits) (x : RowPt) (y : ColPt) (t : Seg) :
    Q4Matrix.segment (logical m u) x y t=
      project (original m t) (coords x y)+change u x y t := by
  rw [← patches]
  unfold Q4Matrix.segment folded project
  rw [← sum_add_distrib,← Equiv.sum_comp (bind Bool),Fintype.sum_prod_type]
  apply sum_congr rfl
  intro i _
  rw [sum_mul]
  exact sum_congr rfl fun r _ => by simp only [logical,order]; ring

end
end Akita.Q4Patch
