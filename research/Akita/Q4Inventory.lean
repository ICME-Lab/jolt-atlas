import Akita.Q4Interval

/-! I0797. The four early forests in numeric order. -/
namespace Akita.Q4Inventory
open Q4Words Q4Bags Q4Interval Q4Rational Q4Ranges Finset RowCheck
open Q4Path (Forest)
noncomputable section

def address (b : Bool) (i : ℕ) :=
  Q4Raw.site ((if b then 2048 else 0)+i/524288) (i/512) i
def words (b : Bool) := forest 1 29 (address b)
abbrev Half := Fin (2^30)
def serial : Site ≃ Half ⊕ Half :=
  ((Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv).trans
    (finSumFinEquiv (m:=2^30) (n:=2^30)).symm

/--
id: F6272
from: [I0797, F6015, F6229, F6271]
keywords: [both word halves, address, time, lane, 2048 planes]

The leading half bit selects 2048 planes. Each of their low
30-bit addresses agrees with the numerical array layout.
-/
theorem halves (i : Half) :
    serial.symm (.inl i)=address false i.val ∧ serial.symm (.inr i)=address true i.val := by
  have h : i.val<1073741824 := i.isLt
  constructor
  · apply serial.injective
    rw [Equiv.apply_symm_apply]
    apply finSumFinEquiv.injective
    rw [serial,Equiv.trans_apply,Equiv.apply_symm_apply]
    apply Fin.ext
    change i.val=i.val%512+512*(i.val/512%1024)+524288*((0+i.val/524288)%4096)
    omega
  apply serial.injective
  rw [Equiv.apply_symm_apply]
  apply finSumFinEquiv.injective
  rw [serial,Equiv.trans_apply,Equiv.apply_symm_apply]
  apply Fin.ext
  change 1073741824+i.val=i.val%512+512*(i.val/512%1024)+524288*((2048+i.val/524288)%4096)
  omega

/--
id: F6273
from: [I0797, F5920, F6010, F6271, F6272]
keywords: [two range trees, 2^31 words, full multiset, no padding]

The two word roots together cover every site. No assumption on
the assigned field value or the wide alphabet is needed.
-/
theorem complete :
    leaves (Q4Path.root (words false))+leaves (Q4Path.root (words true))=allWords.val := by
  have e : allWords=univ := Classical.choose_spec
    (show ∃ s : Finset Site, s=univ from ⟨univ,rfl⟩)
  have h := Equiv.sum_comp serial.symm (fun i => ({i} : Multiset Site))
  rw [Fintype.sum_sum_type] at h
  have a (i) := (halves i).1
  have b (i) := (halves i).2
  simp only [a,b] at h
  rw [words,words,Q4Interval.all,Q4Interval.all,e]
  refine h.trans ?_
  simpa only [Multiset.map_id] using Q4Cover.bag univ (id : Site → Site)

def code (b : Bool) (j : Col) := (if b then 32 else 0)+j.val
def rootIndex (b : Bool) (j : Col) := Q4Scatter.bits 6 (code b j)
def binAddr (b : Bool) (i : ℕ) : Addr :=
  if b then .inr (Q4Raw.idx i) else .inl (Q4Raw.idx i)
def label (q : Bool) (i : ℕ) : Bin :=
  (decide (32 ≤ i/2^(width q)),Q4Raw.idx (i/2^(width q)),binAddr q i)
def bins (q : Bool) := forest 6 (width q) (label q)

/--
id: F6274
from: [I0797, F5998, F6266]
keywords: [binary product, count column, order, 16 bits, 20 bits]

The six high bits select the column and the type of product.
The low bits give its alphabet address.
-/
theorem offset (q b : Bool) (j : Col) (i : ℕ) (t : i<2^width q) :
    label q (2^width q*code b j+i)=(b,j,binAddr q i) := by
  have h : (2^width q*code b j+i)/2^width q=code b j := by
    rw [add_comm,Nat.add_mul_div_left _ _ (by omega),Nat.div_eq_of_lt t,zero_add]
  unfold label
  rw [h]
  apply Prod.ext
  · change decide (32≤code b j)=b
    cases b <;> simp [code]
  refine Prod.ext (Fin.ext ?_) ?_
  · change code b j%32=j.val
    cases b <;> simp [code]
  change binAddr q _=_
  cases q <;> simp only [binAddr,width,Bool.false_eq_true,if_false,if_true]
  · apply congrArg Sum.inl
    exact Fin.ext (by change (65536*code b j+i)%65536=i%65536;omega)
  apply congrArg Sum.inr
  exact Fin.ext (by change (1048576*code b j+i)%1048576=i%1048576;omega)

/--
id: F6275
from: [I0797, F6270, F6274]
keywords: [64 roots, count tree, fixed high bits, branch coverage]

Each of the 64 reported roots covers exactly one alphabet.
-/
theorem branch (q b : Bool) (j : Col) :
    leaves (bins q (rootIndex b j))=
    ∑ i : Fin (2^width q), ({(b,j,binAddr q i.val)} : Multiset Bin) := by
  rw [bins,Q4Interval.forest,rootIndex,Q4Interval.index _ (by cases b <;> norm_num [code] <;> omega),block,
    ← Fin.sum_univ_eq_sum_range (fun i => ({label q (2^width q*code b j+i)} : Multiset Bin))]
  exact sum_congr rfl fun i _ => by rw [offset _ _ _ _ i.isLt]

/--
id: F6276
from: [I0797, F5998, F6010, F6275]
keywords: [count roots, tagged alphabets, neither missing nor excess addresses]

Multiplying the two corresponding roots uses both alphabets
exactly once for every count column.
-/
theorem columns (b : Bool) (j : Col) :
    leaves (bins false (rootIndex b j))+leaves (bins true (rootIndex b j))=
      allCells.val.map (fun i => (b,j,i)) := by
  have a : allCells=univ := Classical.choose_spec
    (show ∃ s : Finset Addr, s=univ from ⟨univ,rfl⟩)
  rw [branch,branch,a,← Q4Cover.bag,Fintype.sum_sum_type]
  apply congrArg₂ (· + ·)
  · change (∑ i : Fin 65536, ({(b,j,Sum.inl (Q4Raw.idx i.val))} : Multiset Bin))=_
    refine sum_congr rfl fun i _ => ?_
    rw [show Q4Raw.idx i.val=i from Fin.ext (Nat.mod_eq_of_lt i.isLt)]
  change (∑ i : Fin 1048576, ({(b,j,Sum.inr (Q4Raw.idx i.val))} : Multiset Bin))=_
  refine sum_congr rfl fun i _ => ?_
  rw [show Q4Raw.idx i.val=i from Fin.ext (Nat.mod_eq_of_lt i.isLt)]

end
end Akita.Q4Inventory
