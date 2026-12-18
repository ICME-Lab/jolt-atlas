import Akita.Q4Nine

/-! I0788. Low-key-first physical order. The first 512 diagonals
are outside the reflected triangles. -/
namespace Akita.Q4Packing
open Q4Histogram Q4Rational Q4Labels Finset
noncomputable section

abbrev Pos := Fin 1024
abbrev Lane := Fin 512
abbrev Pair := {p : Pos × Pos // p.2.val≤p.1.val}
abbrev Time := (t : Pos) × Fin (t.val+1)
abbrev Folded := (Lane × Pos) ⊕ Lane

def unpack : Folded → Pair
  | .inl (u,k) =>
    if a : k.val≤512+u.val then ⟨(⟨512+u.val,by omega⟩,k),a⟩
    else ⟨(⟨511-u.val,by omega⟩,⟨1023-k.val,by omega⟩),by dsimp; omega⟩
  | .inr t => ⟨(⟨t.val,by omega⟩,⟨t.val,by omega⟩),le_rfl⟩

def pack (p : Pair) : Folded :=
  if ht : 512≤p.val.1.val then .inl (⟨p.val.1.val-512,by omega⟩,p.val.2)
  else if p.val.1=p.val.2 then .inr ⟨p.val.1.val,by omega⟩
  else .inl (⟨511-p.val.1.val,by omega⟩,⟨1023-p.val.2.val,by omega⟩)

/--
id: F6005
from: [I0788, F5571, F4483]
keywords: [reflected triangle, causal attention, strict lower rows, inclusive upper rows]

Every causal pair has exactly one physical address. Rows with
index below 512 get a separate diagonal, including row zero.
-/
theorem reflected : Function.LeftInverse unpack pack ∧ Function.RightInverse unpack pack := by
  constructor
  · rintro ⟨⟨t,k⟩,h⟩
    dsimp only at h
    simp only [pack]
    split_ifs <;> simp only [unpack,Subtype.ext_iff] <;> try split_ifs
    all_goals (simp only [Prod.mk.injEq,Fin.ext_iff,true_and,and_true] at *; omega)
  · rintro (⟨u,k⟩|t)
    · simp only [unpack]
      split_ifs <;> simp only [pack] <;> split_ifs <;> try omega
      all_goals (simp only [Sum.inl.injEq,Prod.mk.injEq,Fin.ext_iff,and_true] at *; omega)
    · simp only [unpack,pack]
      split_ifs <;> first | rfl | omega

def reflect : Folded ≃ Pair := ⟨unpack,pack,reflected.2,reflected.1⟩
def time : Time ≃ Pair where
  toFun p := ⟨(p.1,⟨p.2.val,by have := p.2.isLt; omega⟩),by dsimp; omega⟩
  invFun p := ⟨p.val.1,⟨p.val.2.val,by have := p.property; omega⟩⟩
  left_inv _ := rfl
  right_inv _ := rfl

abbrev Gate := Fin 36 × Pos × Fin 9728
abbrev Head := Fin 36 × Fin 32
abbrev Site := Gate ⊕ (Head × Time)
def gate (i : Gate) : Fin 358612992 :=
  ⟨i.2.2.val%512+512*(i.2.1.val+1024*(19*i.1.val+i.2.2.val/512)),by omega⟩
def unGate (i : Fin 358612992) : Gate :=
  (⟨i.val/9961472,by omega⟩,⟨i.val/512%1024,by omega⟩,
    ⟨512*(i.val/524288%19)+i.val%512,by omega⟩)

/--
id: F6006
from: [I0788, F4483]
keywords: [gate input, physical address, time minor, layer stride, nineteen tiles]

The first slab boundary may split a layer. The tile rule remains
a bijection across that split.
-/
theorem tiles : Function.LeftInverse unGate gate ∧ Function.RightInverse unGate gate := by
  constructor
  · rintro ⟨l,t,j⟩
    simp only [gate,unGate,Prod.mk.injEq,Fin.ext_iff]
    omega
  · intro i
    simp only [gate,unGate,Fin.ext_iff]
    omega

def headIndex : Head ≃ Fin 1152 := finProdFinEquiv
def slot : (Head × Time) ≃ Fin (603979776+589824) :=
  (Equiv.prodCongr headIndex (time.trans reflect.symm)).trans
    ((Equiv.prodSumDistrib _ _ _).trans
      ((Equiv.sumCongr
        ((Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv)
        finProdFinEquiv).trans finSumFinEquiv))

def locate : Site ≃ Occ :=
  (Equiv.sumCongr (Equiv.mk gate unGate tiles.1 tiles.2) slot).trans finSumFinEquiv

/--
id: F6007
from: [I0788, F6005, F6006]
keywords: [occurrence slots, SiLU, grouped attention, causal key, complete sum]

The physical occupancy is the sum over all layers, every gate,
and every query with its full causal history.
-/
theorem each {M : Type*} [AddCommMonoid M] (f : Occ → M) :
    (∑ i, f i)=(∑ g : Gate, f (locate (.inl g)))+
      ∑ h : Head, ∑ t : Pos, ∑ j : Fin (t.val+1), f (locate (.inr (h,⟨t,j⟩))) := by
  rw [← Equiv.sum_comp locate,Fintype.sum_sum_type]
  apply congrArg (fun v => (∑ g : Gate, f (locate (.inl g)))+v)
  rw [Fintype.sum_prod_type]
  exact sum_congr rfl fun h _ => Fintype.sum_sigma (fun a : Time => f (locate (.inr (h,a))))

/--
id: F6008
from: [I0788, F6005, F6006]
keywords: [slab boundary, physical column, query head, key address, diagonal]

Each address has the indicated linear index, before splitting the
contiguous range into the five wire trees.
-/
theorem positions (i : Gate) (h : Head) (t : Time) :
    (locate (.inl i)).val=(gate i).val ∧
    (locate (.inr (h,t))).val=358612992+
      match pack (time t) with
      | .inl (u,k) => k.val+1024*u.val+524288*(h.2.val+32*h.1.val)
      | .inr d => 603979776+(d.val+512*(h.2.val+32*h.1.val)) := by
  refine ⟨rfl,?_⟩
  change (358612992 + (slot (h,t)).val)=_
  have e (x : Folded) : (slot (h,time.symm (reflect x))).val =
      match x with
      | .inl (u,k) => k.val+1024*u.val+524288*(h.2.val+32*h.1.val)
      | .inr d => 603979776+(d.val+512*(h.2.val+32*h.1.val)) := by
    simp only [slot,Equiv.trans_apply,Equiv.prodCongr_apply,Prod.map_apply,Equiv.apply_symm_apply,
      Equiv.symm_apply_apply]
    rcases x with ⟨u,k⟩|d <;> rfl
  have f := e (reflect.symm (time t))
  rw [Equiv.apply_symm_apply,Equiv.symm_apply_apply] at f
  exact congrArg (358612992 + ·) f

end
end Akita.Q4Packing
