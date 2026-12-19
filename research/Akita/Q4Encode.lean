import Akita.Q4Bucket

/-! I0798. Honest typed addresses have exact linear encodings. -/
namespace Akita.Q4Encode
open Q4Words Q4Field Q4Overflow Q4Bucket Finset
open scoped Q4Field
noncomputable section

def number : Addr → ℕ
  | .inl i => i.val
  | .inr i => i.val
def kind : Addr → Base
  | .inl _ => 0
  | .inr _ => 1
def write (a : Addr) (i : BitId) : Base :=
  if i.val<20 then digit (number a) i.val
  else if i.val=20 then kind a else kind a-digit (number a) (i.val-5)

/--
id: F6290
from: [I0798, F6287, F6288]
keywords: [high symbol, complementary high bits, typed encoding, linear conditions]

Both alphabets admit the auxiliary complements. Repeated symbols
may be encoded by repeating the vector unchanged.
-/
theorem legal (a : Addr) : Q4Bucket.valid (write a) := by
  constructor
  · intro i
    unfold write
    split
    · unfold digit
      split <;> simp [bit]
    split
    · cases a <;> simp [bit,kind]
    cases a with
    | inl v =>
      have t : v.val<2^(i.val-5) :=
        v.isLt.trans_le (Nat.pow_le_pow_right (by decide : 0<(2:ℕ)) (show 16 ≤ i.val-5 by omega))
      simp [number,kind,digit,Nat.testBit_lt_two_pow t,bit]
    | inr v =>
      simp only [kind,number,digit]
      split <;> simp [bit]
  intro j
  have h : 16+j.val<20 := by omega
  have i : ¬21+j.val<20 := by omega
  have k : 21+j.val≠20 := by omega
  simp only [Q4Bucket.test,write,typeBit,h,i,k,if_false,if_true,
    show 21+j.val-5=16+j.val by omega]
  change digit (number a) (16+j.val)+(kind a-digit (number a) (16+j.val))-kind a=0
  ring

/--
id: F6291
from: [I0798, F6289, F6290]
keywords: [two piece integer, 16 low bits, 4 high bits, exact encoding]

The split representation preserves the exact twenty-bit value
even when the high and low parts are both nonzero.
-/
theorem numeric (a : Addr) :
    Q4Aux.pack (lo (write a)) 16+65536*Q4Aux.pack (hi (write a)) 4=(number a:Base) := by
  have bound : number a<1048576 := by cases a <;> simp only [number] <;> omega
  have l := pack 16 (number a%2^16) (by decide) (Nat.mod_lt _ (by decide))
    (lo (write a)) (by
      intro j h
      simp only [lo,write,digit,Nat.testBit_mod_two_pow,decide_eq_true h,Bool.true_and,if_pos (show j.val<20 by omega)])
  have u := pack 4 (number a/2^16) (by decide) (by norm_num; omega) (hi (write a)) (by
    intro j h
    simp only [hi,write,digit,Nat.testBit_div_two_pow,Nat.mod_eq_of_lt h,
      if_pos (show j.val+16<20 by omega),Nat.add_comm 16])
  rw [l,u]
  have v := congrArg (Nat.cast (R:=Base)) (Nat.mod_add_div (number a) 65536)
  simpa only [Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat] using v

/--
id: F6292
from: [I0798, F5919, F6288, F6290, F6291]
keywords: [linear encoding, all typed keys, range factor, completeness]

The image of valid 25-bit rows is exactly the original alphabet.
-/
theorem read (a : Addr) : key (write a)=cell a := by
  rw [key,numeric]
  have h : typeBit (write a)=kind a := by rfl
  rw [h]
  cases a <;> simp [cell,number,kind,code]

end
end Akita.Q4Encode
