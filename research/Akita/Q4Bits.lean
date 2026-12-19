import Akita.Q4RowFold

/-! I0792. Low bits first throughout the reader. -/
namespace Akita.Q4Bits
open Finset Q4Scatter Suffix RowCheck
noncomputable section

variable {F : Type} [Field F] {n m : ℕ}

def head (n m : ℕ) (x : V F (n+m)) : V F n := fun i => x (Fin.castAdd m i)
def tail (n m : ℕ) (x : V F (n+m)) : V F m := fun i => x (Fin.natAdd n i)
def wt (x : V F n) (i : ℕ) := eqWeight x (bits n i)

/--
id: F6160
from: [I0792, F6050, F1484]
keywords: [binary index, low bit first, contiguous halves, multilinear evaluation]

A contiguous low coordinate block gives the fastest varying
subscript. The high number need not be in range.
-/
theorem cut (x : V F (n+m)) (h l : ℕ) (b : l<2^n) :
    wt x (2^n*h+l)=wt (head n m x) l*wt (tail n m x) h := by
  unfold wt eqWeight
  rw [Fin.prod_univ_add]
  congr 1
  · apply prod_congr rfl
    intro i _
    simp only [bits,Fin.val_castAdd,Nat.testBit_two_pow_mul_add _ b,if_pos i.isLt,head]
  · apply prod_congr rfl
    intro i _
    simp only [bits,Fin.val_natAdd,Nat.testBit_two_pow_mul_add _ b,
      if_neg (show ¬n+i.val<n by omega),Nat.add_sub_cancel_left,tail]

def order (n : ℕ) : Fin (2^n) → Row n := fun i => bits n i.val

/--
id: F6161
from: [I0792, F6050, F0114]
keywords: [all binary indices, full cube, finite addresses, little endian]

All addresses occur once in integer order.
-/
theorem bijective (n : ℕ) : Function.Bijective (order n) := by
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  refine ⟨fun i j t => Fin.ext (distinguish _ _ i.isLt j.isLt (congrFun t)),?_⟩
  simp [Row]

def cube (n : ℕ) : Fin (2^n) ≃ Row n := Equiv.ofBijective _ (bijective n)

/--
id: F6162
from: [I0792, F6161, F0114]
keywords: [sum of weights, power of two domain, range checks]

Summing over a whole lane or time vector removes it, including
when an endpoint equals zero or one.
-/
theorem mass (x : V F n) : (∑ i : Fin (2^n), wt x i.val)=1 := by
  change (∑ i, eqWeight x (cube n i))=1
  rw [Equiv.sum_comp]
  simpa using (neg_add_eq_zero.mp (cancellation 1 x)).symm

/--
id: F6163
from: [I0792, F6160, F6161]
keywords: [wire, iterative array, upper half, equality polynomial]

The loop in wire.rs retains the old index for the lower half and
appends the upper value at the same old index plus the old length.
-/
theorem extend (x : V F (n+1)) (l : ℕ) (b : l<2^n) :
    wt x l=wt (head n 1 x) l-wt (head n 1 x) l*tail n 1 x 0 ∧
    wt x (2^n+l)=wt (head n 1 x) l*tail n 1 x 0 := by
  have zero : wt (tail n 1 x) 0=1-tail n 1 x 0 := by simp [wt,eqWeight,bits]
  have one : wt (tail n 1 x) 1=tail n 1 x 0 := by simp [wt,eqWeight,bits]
  exact ⟨by simpa only [zero,mul_zero,zero_add,mul_sub,mul_one] using cut x 0 l b,
    by simpa only [one,mul_one] using cut x 1 l b⟩

end
end Akita.Q4Bits
