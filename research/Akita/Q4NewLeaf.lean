import Akita.Q4OneDraw

/-! I0799. Assign the recoded count gates to the existing pair
of 64-root numerical arrays. -/
namespace Akita.Q4NewLeaf
open Q4Field Q4Words Q4Inventory Q4Bags Q4Overflow Q4Bucket Q4Checksums
  Q4OneDraw Q4Rational Q4Ranges Finset
open scoped Q4Field
noncomputable section

variable (s : Source) (x : E × E)
def pair (b : Bool) (v : Base) := x.2-(if b then 1-inc v else inc v)
def extra (i : ℕ) :=
  if i<count s then x.1-key (Q4Reserve.row s (Q4Raw.idx i)) else 1
def leaf (i : Bin) :=
  if i.2.1.val<25 then gate s x i
  else match i.2.2 with
    | .inl j => if i.2.1.val=25 then (if i.1 then 1 else extra s x j.val)
      else pair x i.1 (s.bit i.2.1 i.2.2)
    | .inr _ => pair x i.1 (s.bit i.2.1 i.2.2)
def price (u : Tensor) (q b : Bool) (j : Col) := u q (rootIndex b j)
def genuine (u : Tensor) (q : Bool) :=
  u q=Q4Path.reduce (leaf s x) (bins q)
variable (u : Tensor)

/--
id: F6318
from: [I0799, F6275, F6276]
keywords: [concrete count tree, array, order, arbitrary gating]

The value at each genuine root is the product on the individual
alphabet, with precisely its label and operation bit fixed.
-/
theorem one (q b : Bool) (j : Col) (h : genuine s x u q) :
    price u q b j=∏ i : Domain q, leaf s x (b,j,pos q i) := by
  rw [price,h,Q4Path.reduce,branch, Q4Cover.bag,Multiset.map_map]
  rfl

/--
id: F6319
from: [I0799, F6276, F6318]
keywords: [low counts, first 25 columns, old leaf formula]

Both the word factor and the binary population test on a low
column retain the old joint product on the two alphabets.
-/
theorem ordinary (b : Bool) (j : Col) (a : j ∈ below) (h : ∀ q, genuine s x u q) :
    price u false b j*price u true b j=∏ i ∈ allCells, gate s x (b,j,i) := by
  rw [price,price,h false,h true,Q4Path.reduce,Q4Path.reduce,← Multiset.prod_add,
    ← Multiset.map_add,Q4Inventory.columns,Multiset.map_map]
  change (∏ i ∈ allCells, leaf s x (b,j,i))=_
  exact prod_congr rfl fun i _ => if_pos (mem_filter.mp a).2

/--
id: F6320
from: [I0799, F6307, F6310, F6318]
keywords: [complemented column, reserved bits, two roots, reflected check]

The product of two correctly computed upper roots equals the
left side of the complemented monic test.
-/
theorem reflected (q : Bool) (j : Col) (a : Q4Checksums.bound q≤j.val)
    (h : genuine s x u q) :
    (price u q false j*price u q true j=(x.2*(x.2-1))^(2^width q)) ↔
    Q4Reflect.matchesAt univ (arr s q j) x.2 := by
  have aux (i : Domain q) (b : Bool) :
      leaf s x (b,j,pos q i)=pair x b (arr s q j i) := by
    cases q
    · change 26≤j.val at a
      simp only [leaf,pos,arr,binAddr,Bool.false_eq_true,if_false,
        if_neg (show ¬j.val<25 by omega),if_neg (show j.val≠25 by omega)]
    change 25≤j.val at a
    simp only [leaf,pos,arr,binAddr,if_true,if_neg (show ¬j.val<25 by omega)]
  rw [one s x u _ _ _ h,one s x u _ _ _ h,Q4Reflect.matchesAt,card_univ,Fintype.card_fin]
  simp only [aux,pair,Bool.false_eq_true,if_false,if_true]

/--
id: F6321
from: [I0799, F6283, F6314]
keywords: [unit padding, 64 active keys, high root, narrow domain]

The inactive positions are units. The first factor above the
low columns thus has no dependence on any unallocated key.
-/
theorem tail : (∏ i : Fin 65536, extra s x i.val)=high s x.1 := by
  rw [high]
  simp only [extra,← prod_filter]
  have c := (fits s).1
  refine prod_bij (fun i hi => (⟨i.val,by have := (mem_filter.mp hi).2;omega⟩ : SlotId))
    (fun i hi => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hi).2⟩)
    (fun i _ j _ p => Fin.ext (congrArg (fun t : SlotId => t.val) p)) ?_ ?_
  · intro i hi
    exact ⟨⟨i.val,by omega⟩,mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hi).2⟩,rfl⟩
  intro i hi
  have e : i.val<64 := (mem_filter.mp hi).2.trans_le c
  rw [show Q4Raw.idx i.val=(⟨i.val,e⟩ : SlotId) from Fin.ext (Nat.mod_eq_of_lt e)]

/--
id: F6322
from: [I0799, F6318, F6321]
keywords: [high product, direct linear factors, narrow root 25]

Narrow root 25 yields the whole overflow product. Its sibling
operation at offset 32 is identically one on the genuine tree.
-/
theorem last (h : genuine s x u false) :
    price u false false 25=high s x.1 ∧ price u false true 25=1 := by
  rw [one s x u _ _ _ h,one s x u _ _ _ h,← tail]
  have a (i : Fin 65536) : pos false i=.inl i := congrArg Sum.inl (Fin.ext (Nat.mod_eq_of_lt i.isLt))
  change (∏ i : Fin 65536, leaf s x (false,25,pos false i))=_ ∧
    (∏ i : Fin 65536, leaf s x (true,25,pos false i))=_
  simp only [a,leaf,show (25:Col).val=25 by rfl,
    lt_self_iff_false,if_false,if_true,Bool.false_eq_true,prod_const_one,and_self]

end
end Akita.Q4NewLeaf
