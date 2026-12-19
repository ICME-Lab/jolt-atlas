import Akita.Q4Upgrade

/-! I0800. One independent block can contain both sets of final
tags. No claim about a hash implementation enters these identities. -/
namespace Akita.Q4Blocks
open Q4Tape Q4Field Q4LastTag Q4Formula Q4Cubic Suffix
open scoped Q4Field
noncomputable section

variable {Ω A B C : Type*}

def rename (d : Draw Ω A) (e : A ≃ B) : Draw Ω B where
  get w := e (d.get w)
  put w a := d.put w (e.symm a)
  read w a := by simp only [d.read,Equiv.apply_symm_apply]
  undo w a := by simp only [Equiv.symm_apply_apply,d.undo]

def left (d : Draw Ω (A × B)) : Draw Ω A where
  get w := (d.get w).1
  put w a := d.put w (a,(d.get w).2)
  read w a := by rw [d.read]
  undo w a := by rw [d.read];exact d.undo _ _

def right (d : Draw Ω (A × B)) : Draw Ω B where
  get w := (d.get w).2
  put w b := d.put w ((d.get w).1,b)
  read w b := by rw [d.read]
  undo w b := by rw [d.read];exact d.undo _ _

/--
id: F6367
from: [I0800, F5891, F6333]
keywords: [disjoint responses, one draw, suffix exchange, independent tags]

Changing one part preserves the other response, and a fixed
function stays fixed under either partial replacement.
-/
theorem slices (d : Draw Ω (A × B)) (f : Ω → C) (h : Fixed d f) :
    Fixed (left d) f ∧ Fixed (right d) f ∧
    Fixed (left d) (right d).get ∧ Fixed (right d) (left d).get :=
  ⟨fun w _ => h w _,fun w _ => h w _,fun _ _ => by simp only [right,left,d.read],
    fun _ _ => by simp only [left,right,d.read]⟩

def vec (n m : ℕ) : V E (n+m) ≃ V E n × V E m :=
  (finSumFinEquiv.symm.arrowCongr (Equiv.refl E)).trans
    (Equiv.sumArrowEquivProdArrow _ _ _)
def tag : Family ≃ Fin 35 :=
  (Equiv.sumCongr finTwoEquiv.symm (finSumFinEquiv (m:=29) (n:=4))).trans finSumFinEquiv
def parts : V E 81 ≃ Words × Fresh :=
  (vec 32 49).trans (Equiv.prodCongr (Equiv.refl _)
    ((vec 14 35).trans (Equiv.prodCongr (Equiv.refl _) (tag.symm.arrowCongr (Equiv.refl E)))))

/--
id: F6368
from: [I0800, F6330, F6367]
keywords: [81 elements, 32 row tags, 14 probes, 35 labels, bulk response]

The split gives cells 0 to 31 to the old claims, 32 to 45 to
the new point, then 46 to 80 to counts, limbs and complements.
-/
theorem offsets (x : V E 81) :
    (∀ i, (parts x).1 i=x ⟨i.val,by omega⟩) ∧
    (∀ j, (parts x).2.1 j=x ⟨32+j.val,by omega⟩) ∧
    (∀ t, (parts x).2.2 t=x ⟨46+(tag t).val,by omega⟩) ∧
    tag (.inl false)=0 ∧ tag (.inl true)=1 ∧
    (∀ i, (tag (.inr (.inl i))).val=2+i.val) ∧
    (∀ j, (tag (.inr (.inr j))).val=31+j.val) := by
  refine ⟨fun _ => rfl,fun _ => rfl,?_,rfl,rfl,fun _ => rfl,?_⟩
  · intro t
    change x ⟨32+(14+(tag t).val),_⟩=_
    exact congrArg x (Fin.ext (Nat.add_assoc 32 14 (tag t).val).symm)
  intro j
  change 2+(29+j.val)=_
  rw [← Nat.add_assoc]

variable (d : Draw Ω (V E 81))
def rowCoins := left (rename d parts)
def finalCoins := right (rename d parts)
def applied (u : Ω → E) (e : Ω → Words) (w : Ω) :=
  u w+AffineBatch.form (e w) ((rowCoins d).get w)

/--
id: F6369
from: [I0800, F6142, F6333, F6367, F6368]
keywords: [same draw, prior error, chronology, row tags, independent coordinates]

The signed scalar after row tags remains fixed for F6333 even
though all 81 challenges may be produced in one block. All arrays
and both parts of the original scalar must precede the block.
-/
theorem fresh (u : Ω → E) (e : Ω → Words) (f : Ω → C)
    (a : Fixed d u) (b : Fixed d e) (c : Fixed d f) :
    Fixed (rowCoins d) u ∧ Fixed (rowCoins d) e ∧
    Fixed (finalCoins d) (applied d u e) ∧ Fixed (finalCoins d) f := by
  obtain ⟨r,s,_,t⟩ := slices (rename d parts) u (fun w _ => a w _)
  obtain ⟨p,v,_⟩ := slices (rename d parts) e (fun w _ => b w _)
  refine ⟨r,p,?_,(slices (rename d parts) f (fun w _ => c w _)).2.1⟩
  intro w y
  unfold applied rowCoins finalCoins
  rw [s,v,t]

/--
id: F6370
from: [I0800, F6368, F6369, O0418]
keywords: [SHAKE, eight per block, application bytes, extra responses]

In the reader's block accounting, replacing 4 and 32 by 2 and
81 adds 47 extension outputs and seven bulk requests per lane.
The unchanged absorbed byte lengths are a separate requirement.
-/
theorem dimensions :
    Fintype.card Family=35 ∧ 2+(32+14+35)=4+32+47 ∧
    (81+7)/8=(32+7)/8+7 ∧ (20868:ℕ)+47=20915 ∧ (5906:ℕ)+7=5913 := by
  exact ⟨Fintype.card_congr tag |>.trans (Fintype.card_fin _),by decide⟩

end
end Akita.Q4Blocks
