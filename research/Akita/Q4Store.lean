import Akita.Q4Payable

/-! I0800. Count columns are signed reads on 68 consecutive
planes, including the width-16 columns crossing the time axis. -/
namespace Akita.Q4Store
open Q4Field Q4Low Q4Words Q4Raw Q4Payable
open scoped Q4Field
noncomputable section

abbrev Place := Col × Addr
def number : Place → ℕ
  | (j,.inl i) => 65536*j.val+i.val
  | (j,.inr i) => 2097152+1048576*j.val+i.val

def index (a : Place) : Cell :=
  (idx (1946+number a/524288),idx (number a/512),idx (number a))
def position (i : Cell) := (i.1.val-1946)*524288+512*i.2.1.val+i.2.2.val
def inCount (i : Cell) := 1946 ≤ i.1.val ∧ i.1.val < 2014
def get (x : Raw) (j : Col) (v : Addr) :=
  let i := index (j,v)
  x i.1 i.2.1 i.2.2
def put (s : Source) (x : Raw) : Source := {s with bit := get x}

/--
id: F6351
from: [I0800, F6229, F6274, E05656]
keywords: [count address, reserved planes, width 16, width 20, column stride]

The physical counts occupy planes 1946 through 2013. Their index
never aliases a direct word. The complete flat offset is recovered.
-/
theorem bounds (a : Place) :
    inCount (index a) ∧ position (index a)=number a ∧
    ¬ Direct (index a).1.val (index a).2.1.val := by
  have h : number a<35651584 := by
    rcases a with ⟨j,i|i⟩ <;> simp only [number] <;> omega
  simp only [inCount,Direct,position,index,idx]
  omega

/--
id: F6352
from: [I0800, F6293, F6294, F6351]
keywords: [count address, no overlap, auxiliary bits, columns]

No two entries of the auxiliary and original count families
read the same physical cell.
-/
theorem separate : Function.Injective index := by
  intro a b e
  have h := (bounds a).2.1.symm.trans ((congrArg position e).trans (bounds b).2.1)
  rcases a with ⟨j,i|i⟩ <;> rcases b with ⟨l,k|k⟩ <;> simp only [number] at h
  · exact Prod.ext (Fin.ext (by dsimp only; omega)) (congrArg Sum.inl (Fin.ext (by omega)))
  · omega
  · omega
  exact Prod.ext (Fin.ext (by dsimp only; omega)) (congrArg Sum.inr (Fin.ext (by omega)))

/--
id: F6353
from: [I0800, F6351, F6352]
keywords: [count address, inverse, no spare count cell, two alphabets]

Every cell of the 68 planes has a preimage. Wide columns use
two planes each. Eight narrow columns share one plane.
-/
theorem cover (i : Cell) (h : inCount i) : ∃ a, index a=i := by
  unfold inCount at h
  have t : position i<35651584 := by unfold position;omega
  have getIndex (a) (u : number a=position i) : index a=i := by
    simp only [index,idx,u,position]
    exact Prod.ext (Fin.ext (by dsimp only; omega)) (Prod.ext (Fin.ext (by dsimp only; omega)) (Fin.ext (by dsimp only; omega)))
  by_cases v : position i<2097152
  · exact ⟨_,getIndex (⟨position i/65536,by omega⟩,.inl (idx (position i)))
      (by simp only [number,idx];omega)⟩
  exact ⟨_,getIndex (⟨(position i-2097152)/1048576,by omega⟩,.inr (idx (position i)))
    (by simp only [number,idx];omega)⟩

/--
id: F6354
from: [I0800, F6294, F6295, F6351, F6352]
keywords: [physical write, new count table, disjoint allocation, exterior gate]

Any proposed count assignment can be installed at once, keeping
every other cell, in particular the exterior gate data, unchanged.
-/
theorem install (x : Raw) (s : Source) : ∃ y, put s y=s ∧ Q4Raw.ext y=Q4Raw.ext x ∧
    ∀ i : Cell, ¬ inCount i → y i.1 i.2.1 i.2.2=x i.1 i.2.1 i.2.2 := by
  classical
  let y : Raw := fun p t j => if h : ∃ a, index a=(p,t,j) then
    s.bit h.choose.1 h.choose.2 else x p t j
  have off (i : Cell) (h : ¬ inCount i) : y i.1 i.2.1 i.2.2=x i.1 i.2.1 i.2.2 := by
    apply dif_neg
    rintro ⟨a,r⟩
    change index a=i at r
    exact h (r ▸ (bounds a).1)
  refine ⟨y,?_,?_,off⟩
  · have e : get y=s.bit := by
      funext j v
      have d : ∃ a, index a=index (j,v) := ⟨_,rfl⟩
      simp only [get,y,dif_pos d,separate d.choose_spec]
    unfold put
    rw [e]
  funext j v
  let i : Cell := (idx 1945,idx (32*j.val+v.val/512),idx v.val)
  have z : ¬ inCount i := by change ¬(1946 ≤ 1945 ∧ 1945 < 2014);decide
  exact congrArg (fun a : Base => a+32768) (off i z)

/--
id: F6355
from: [I0800, F6344, F6351]
keywords: [count, signed cell, physical bit, no bias]

All columns use the raw signed value, with no 32768 addition.
-/
theorem read (s : Source) (j : Col) (i : Addr) : Fits (fun x => bits (put s x) j i) :=
  basic.2 (index (j,i))

end
end Akita.Q4Store
