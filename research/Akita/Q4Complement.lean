import Akita.Q4Direct

/-! I0805. One signed rank cancels the unused stored copy of
the positive gate complement, using the true row ordering. -/
namespace Akita.Q4Complement
open Finset Q4Raw Q4Linear Q4Packing Q4Field Q4Direct Q4WordPlane
  Q4Scatter Q4Low
open scoped Q4Field
noncomputable section

abbrev R := Fin 32
def lo (i : R) : Pos := ⟨896+i.val,by omega⟩
def hi (i : R) : Pos := ⟨928+i.val,by omega⟩
def pos (i : R) (j : Lane) : Q4Early.Cell := ⟨512*i.val+j.val,by omega⟩

variable (r : Prices) (x : Raw)
def u (i : R) := plane r 1945*t r false (hi i)
def scalar := ∑ i, u r i*1023
def co := fun i => fill univ hi (fun j => -u r j) i+fill univ lo (fun j => -u r j) i
def correction : Rank := ⟨1945,co r,k r false⟩
def cost := scalar r+32768*(∑ i, co r i)*(∑ j, k r false j)
def debit := cost r+pay (source x) (rank (correction r))
def p (i : Pos) := ∑ j, k r false j*atWord x 1945 i j
def delta (i : R) := u r i*(1023-p r x (lo i)-p r x (hi i))

/--
id: F6470
from: [I0805, F6052, F6245, F6465]
keywords: [sparse correction, two rows, 1023, virtual word, signed rank]

The public constant, rank bias and signed coefficient charge
exactly the deletion of both physical words plus 1023.
-/
theorem rankPrice : debit r x=∑ i, delta r x i := by
  have b : 32768*(∑ i, co r i)*(∑ j, k r false j)+pay (source x) (rank (correction r))=
      ∑ i, co r i*p r x i := by
    refine (Q4Linear.bias (correction r) (source x)).trans ?_
    refine sum_congr rfl fun i _ => ?_
    rw [p,mul_sum]
    exact sum_congr rfl fun j _ => by rw [biased]; simp only [correction,mul_assoc]; rfl
  rw [debit,cost,add_assoc,b,scalar]
  simp only [co,add_mul,sum_add_distrib,linear]
  rw [← sum_add_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by rw [delta]; ring

/--
id: F6471
from: [I0805, F5925, F6018, F6467]
keywords: [positive tail, storage offset, complementary slice, same channel]

Slot 29 has the price of 1023 minus slot 28. The stored
coefficient at slot 29 has no remaining role in this word.
-/
theorem virtual {z : Q4Words.Source} (a : Linked x z) (i : R) (j : Lane) :
    inc (z.word (cell 1945 (hi i) j))=1023-atWord x 1945 (lo i) j := by
  have a1 : cell 1945 (hi i) j=Q4Words.ext 29 (pos i j) := by
    simp only [cell,Q4Words.ext,Prod.mk.injEq,Fin.ext_iff,hi,pos,idx]
    omega
  have a2 : Q4Raw.ext x 28 (pos i j)=word x 1945 (lo i).val j.val := by
    simp only [Q4Raw.ext,word,signed,lo,pos]
    have e : (idx (512*i.val+j.val) : Lane)=idx j.val :=
      Fin.ext (by simp only [idx]; omega)
    rw [e,show 32*(28:Fin 32).val+(512*i.val+j.val)/512=896+i.val by omega]
  rw [a1,a.virtual,a2,map_sub,map_ofNat,atWord]

/--
id: F6472
from: [I0805, F6455, F6470, F6471]
keywords: [correction identity, virtual range, independent time and lane, gate complement]

The change in the row sum is precisely the corresponding term
of the rank correction, without dividing by a time weight.
-/
theorem rowChange {z : Q4Words.Source} (a : Linked x z) (i : R) :
    item r z 1945 (hi i)-atTime r x 1945 (hi i)=delta r x i := by
  have h := (Q4WordPlane.mass r false 1945).2.1
  rw [item,atTime,← sum_sub_distrib,delta,mul_sub,mul_sub,p,p,mul_sum,mul_sum]
  rw [show u r i*1023=∑ j, u r i*1023*k r false j by rw [← mul_sum,h,mul_one],
    ← sum_sub_distrib,← sum_sub_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [virtual x a i j,charge,show side 1945=false by decide,u]
  ring

/--
id: F6473
from: [I0805, F6468, F6470, F6472]
keywords: [whole EXT plane, cancel copy, thirty slices, signed prices, no shortness]

All other rows retain their physical unsigned weights.
-/
theorem whole {z : Q4Words.Source} (a : Linked x z) :
    row r z 1945=base r x 1945+debit r x := by
  let q := fun i => item r z 1945 i-atTime r x 1945 i
  have inj : Function.Injective hi := fun _ _ e => Fin.ext (by
    have t := congrArg Fin.val e
    simp only [hi] at t
    omega)
  change (∑ i, item r z 1945 i)=(∑ i, atTime r x 1945 i)+debit r x
  rw [add_comm,← sub_eq_iff_eq_add,← sum_sub_distrib,rankPrice]
  change (∑ i, q i)=_
  rw [← sum_subset (show univ.image hi ⊆ univ from subset_univ _) ?_,sum_image inj.injOn]
  · exact sum_congr rfl fun i _ => rowChange r x a i
  intro i _ ne
  apply sub_eq_zero.mpr (direct r a _ i ?_)
  unfold Direct
  rw [Nat.mod_eq_of_lt i.isLt]
  by_contra v
  have h : 928 ≤ i.val ∧ i.val<960 := by omega
  exact ne (mem_image.mpr ⟨⟨i.val-928,by omega⟩,mem_univ _,Fin.ext (by simp only [hi];omega)⟩)

end
end Akita.Q4Complement
