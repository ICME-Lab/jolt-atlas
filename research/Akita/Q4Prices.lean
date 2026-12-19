import Akita.Q4Store

/-! I0800. Read each proposed auxiliary charge directly on the
signed source. Neither bitness nor a correct key is assumed. -/
namespace Akita.Q4Prices
open Q4Field Q4Words Q4Raw Q4Bags Q4Reserve Q4Overflow Q4Bucket
  Q4Payable Q4Store Q4Recover Q4NewLeaf Finset
open scoped Q4Field
noncomputable section
variable (s : Source)

/--
id: F6356
from: [I0800, F6305, F6354, F6355]
keywords: [physical recoding, same counts, same words, 68 planes, exterior]

An old formal histogram with a bounded dictionary can be
re-encoded by changing the count planes only, keeping the
original word function and count header.
-/
theorem changed (x : Raw) (b : Q4Early.Bounded (Q4Raw.ext x)) (a : agree s) :
    ∃ y, Q4Recode.ready (put s y) (Q4Raw.ext y) ∧
      ∀ i : Q4Low.Cell, ¬ inCount i → y i.1 i.2.1 i.2.2=x i.1 i.2.1 i.2.2 := by
  obtain ⟨z,v,w,_,r⟩ := Q4Recode.recode s _ b a
  obtain ⟨y,t,e,h⟩ := install x z
  have same : put s y=z := by
    rw [← t]
    cases s; cases z
    dsimp only at v w
    cases v
    cases w
    rfl
  exact ⟨y,by rw [same,e];exact r,h⟩

/--
id: F6357
from: [I0800, F5890, F6346, F6348]
keywords: [digit reconstruction, signed bit, weighted sum, field extension]

Reconstruction is a fixed weighted sum on arbitrary base-field
values. It never multiplies two private entries.
-/
theorem pack (v : Raw → Q4Aux.Bit → Base) (d : ℕ)
    (h : ∀ t, Fits (fun x => inc (v x t))) :
    Fits (fun x => inc (Q4Aux.pack (v x) d)) := by
  simp only [Q4Aux.pack,map_sum,map_mul]
  exact total (range d)
    (fun x t => inc ((2 : Base)^t)*inc (v x ⟨t%16,by omega⟩)) fun _ => ((h _).times _).1

/--
id: F6358
from: [I0800, F6288, F6355, F6357]
keywords: [overflow key, complemented type bit, linear factors, private label]

Every overflow key, including its extension-field marker,
has a physical linear price before its type is checked.
-/
theorem highKey (i : SlotId) :
    Fits (fun x => key (row (put s x) i)) := by
  have z (j : BitId) : Fits (fun x => inc (row (put s x) i j)) :=
    Q4Store.read s _ _
  have a := pack (fun x => lo (row (put s x) i)) 16 (fun t => z ⟨t.val,by omega⟩)
  have b := pack (fun x => hi (row (put s x) i)) 4 (fun t => z ⟨16+t.val%4,by omega⟩)
  simp only [key,map_add,map_mul]
  exact (a.plus (b.times _).1).plus ((z 20).times mark).2

/--
id: F6359
from: [I0800, F6297, F6330, F6344, F6347, F6355, F6357]
keywords: [29 exterior limbs, four complement rows, 14 coordinates, public bias]

The first 29 checks use unsigned EXT and signed count bits.
The last four read only signed count bits with zero tails.
-/
theorem reconstruction (j : Axis) (i : Q4Early.Cell) :
    Fits (fun x => inc (check (put s x) (Q4Raw.ext x) j i)) := by
  cases j with
  | inl l =>
    have z (t : Q4Aux.Bit) :
        Fits (fun x => inc (digits (put s x) (full l) i t)) := by
      have q : (full l).val<29 := l.isLt
      simp only [digits,dif_pos q]
      exact Q4Store.read s _ _
    have a := pack (fun x => digits (put s x) (full l) i) (Q4Aux.width (full l)) z
    simp only [check,Q4Raw.ext,word,map_sub,map_add]
    exact ((basic.2 (idx 1945,idx (32*(full l).val+i.val/512),idx i.val)).plus
      (basic.1 _)).minus a
  | inr k =>
    by_cases h : i.val<64
    · have z (t : BitId) : Fits (fun x => inc (row (put s x) (small i) t)) :=
        Q4Store.read s _ _
      simp only [check,if_pos h,test,typeBit,map_sub,map_add]
      exact ((z ⟨16+k.val,by omega⟩).plus (z ⟨21+k.val,by omega⟩)).minus (z 20)
    simp only [check,if_neg h]
    exact basic.1 _

variable (r : E × E)

/--
id: F6360
from: [I0800, F6319, F6345, F6346, F6347, F6355]
keywords: [old leaves, gate pair, both alphabets, signed coefficient]

Both original count factors are affine on the physical source.
-/
theorem old (i : Bin) : Fits (fun x => gate (put s x) r i) := by
  have h := Q4Store.read s i.2.1 i.2.2
  by_cases b : i.1=true
  · simp only [gate,if_pos b]
    exact (basic.1 _).minus h
  simp only [gate,if_neg b]
  exact (basic.1 _).plus (h.times _).1

/--
id: F6361
from: [I0800, F6320, F6321, F6322, F6355, F6358, F6360]
keywords: [revised count leaf, auxiliary column, complemented gate, unit padding]

All new leaves are affine on the same source. The high-list
cutoff depends only on the public header.
-/
theorem revised (i : Bin) : Fits (fun x => leaf (put s x) r i) := by
  have p (b : Bool) (j : Col) (v : Addr) :
      Fits (fun x => pair r b ((put s x).bit j v)) := by
    cases b
    · exact (basic.1 _).minus (Q4Store.read s j v)
    exact (basic.1 _).minus ((basic.1 _).minus (Q4Store.read s j v))
  rcases i with ⟨b,j,v⟩
  by_cases low : j.val<25
  · simp only [leaf,if_pos low]
    exact old s r _
  cases v with
  | inr i => exact (by simp only [leaf,if_neg low];exact p b j (.inr i))
  | inl i =>
    by_cases a : j.val=25
    · simp only [leaf,if_neg low,if_pos a]
      cases b
      · have c (x : Raw) : count (put s x)=count s := rfl
        by_cases t : i.val<count s
        · simp only [Bool.false_eq_true,if_false,extra,c,if_pos t]
          exact (basic.1 _).minus (highKey s _)
        simp only [Bool.false_eq_true,if_false,extra,c,if_neg t]
        exact basic.1 _
      exact basic.1 _
    simp only [leaf,if_neg low,if_neg a]
    exact p b j (.inl i)

end
end Akita.Q4Prices
