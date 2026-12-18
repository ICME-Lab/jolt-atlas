import Akita.Q4Gate

/-! I0784. Keep pre-challenge label consistency distinct from the
integer consequence of the joint range test. -/
namespace Akita.Q4Early
open Q4Digits Q4Gate SharedDivisor
open Exterior (pair word)
open SharedHigh (rightKey scale)

abbrev Cell := Fin 16384
abbrev Data := Fin 32 → Cell → Z
abbrev Core := {x : ℤ // -3829760≤x ∧ x<4198400}
inductive Slot where
  | fixed (x : Core)
  | neg (j : Fin 13) (i : Cell)
  | pos (i : Cell)

def base (j : Fin 13) : Fin 32 := ⟨j.val,by omega⟩
def upper (j : Fin 13) : Fin 32 := ⟨13+j.val,by omega⟩
def quotient (d : Data) (i : Cell) := 4100+d 26 i+65536*d 27 i

def key (d : Data) : Slot → Z
  | .fixed x => x.val
  | .neg j i => -3829761-(d (base j) i+65536*d (upper j) i)
  | .pos i => 1024*quotient d i+d 28 i-512

def label (r : Table) (d : Data) : Slot → Z
  | .fixed x => r.label x.val
  | .neg _ _ => 0
  | .pos i => quotient d i

def Stable (r : Table) (d : Data) :=
  ∀ i j, key d i=key d j → label r d i=label r d j

open Classical in
noncomputable def atKey (r : Table) (d : Data) (x : Z) :=
  if h : ∃ i, key d i=x then label r d (choose h) else 0

def Lift (w : ℤ) (x : Z) := ∃ a, low w a ∧ (a:Z)=x
def Bounded (d : Data) :=
  (∀ j : Fin 32, j.val<28 → ∀ i, Lift B (d j i)) ∧ ∀ i, Lift 1024 (d 28 i)

/--
id: F5878
from: [I0784, E05529]
keywords: [early dictionary, functional relation, pre-challenge totalization, lookup]

A fixed assignment on all addresses agrees with every slot
exactly when collisions preserve labels. No word ranges are assumed.
-/
theorem stable (r : Table) (d : Data) :
    Stable r d ↔ ∀ i, atKey r d (key d i)=label r d i := by
  constructor
  · intro f i
    have h : ∃ j, key d j=key d i := ⟨i,rfl⟩
    rw [atKey,dif_pos h]
    exact f _ _ (Classical.choose_spec h)
  · intro h i j e
    rw [← h i,← h j,e]

/--
id: F5879
from: [I0784, E05528, F4478]
keywords: [joint range, virtual complement, positive gate extension, ten bits]

A successful joint membership conclusion implies the required
ranges. This implication alone gives no pre-challenge premise.
-/
theorem afterRange (d : Data) (a : ∀ j : Fin 32, j.val<29 → ∀ i, Lift B (d j i))
    (b : ∀ i, Lift B (1023-d 28 i)) : Bounded d := by
  refine ⟨fun j h => a j (by omega),fun i => ?_⟩
  obtain ⟨e,u,v⟩ := a 28 (by decide) i
  obtain ⟨z,x,y⟩ := b i
  have t := SharedHigh.ten _ _ u x (by rw [Int.cast_sub,Int.cast_ofNat,v,y])
  exact ⟨e,⟨t.2.1,by omega⟩,v⟩

/--
id: F5880
from: [I0784, F5857, F5879]
keywords: [negative page, positive extension, signed trace, slot semantics]

The first 29 slices suffice. Physical slice 29 is not read as the
complement. The same assertion applies to an independent bit proof.
-/
theorem slots (r : Table) (d : Data) (a : Bounded d) (s : Slot) :
    Covered r (key d s) (label r d s) := by
  cases s with
  | fixed x => exact ⟨x.val,r.label x.val,.inl ⟨x.property.1,x.property.2,rfl⟩,rfl,rfl⟩
  | neg j i =>
    obtain ⟨l,p,u⟩ := a.1 (base j) (by unfold base; dsimp; omega) i
    obtain ⟨h,q,v⟩ := a.1 (upper j) (by unfold upper; dsimp; omega) i
    refine ⟨-3829761-pair l h,0,.inr (.inl ⟨l,h,p,q,rfl,rfl⟩),?_,by simp [label]⟩
    simp only [key,pair,Int.cast_sub,Int.cast_neg,Int.cast_add,Int.cast_mul,Int.cast_ofNat,u,v]
  | pos i =>
    obtain ⟨l,p,u⟩ := a.1 26 (by decide) i
    obtain ⟨h,q,v⟩ := a.1 27 (by decide) i
    obtain ⟨e,⟨x,y⟩,z⟩ := a.2 i
    refine ⟨rightKey l h e,scale l h,.inr (.inr
      ⟨l,h,e,1023-e,p,q,by unfold word; omega,by unfold word; omega,rfl,rfl,rfl⟩),?_,?_⟩
    all_goals simp only [key,label,quotient,rightKey,scale,pair,Int.cast_sub,
      Int.cast_add,Int.cast_mul,Int.cast_ofNat,u,v,z]; ring

/--
id: F5881
from: [I0784, F0058, F5857, F5880]
keywords: [early consistency, repeated address, signed representative, label]

Once the first 29 slices have the indicated ranges, all duplicate
slots agree, regardless of their weights or use in the lookup.
-/
theorem functional (r : Table) (d : Data) (a : Bounded d) : Stable r d := by
  intro i j same
  obtain ⟨k,v,e,f,g⟩ := slots r d a i
  obtain ⟨k',v',e',f',g'⟩ := slots r d a j
  obtain ⟨b,c⟩ := entry r _ _ e
  obtain ⟨b',c'⟩ := entry r _ _ e'
  have eq := Parity.no_wrap (M:=2^46) b.le b'.le (by decide) (f.trans (same.trans f'.symm))
  rw [← g,← g',c,c',eq]

/--
id: F5882
from: [I0784, F5878, F5880, F5881]
keywords: [support, registered Gate, fixed label, late membership]

After the joint range and support conclusions, the totalized
function fixed before the first pole is the covered label.
-/
theorem covered (r : Table) (d : Data) (a : Bounded d) (x : Z)
    (useKey : ∃ i, key d i=x) : Covered r x (atKey r d x) := by
  obtain ⟨i,rfl⟩ := useKey
  rw [(stable r d).mp (functional r d a) i]
  exact slots r d a i

end Akita.Q4Early
