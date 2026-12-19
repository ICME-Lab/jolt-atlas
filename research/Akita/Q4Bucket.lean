import Akita.Q4Overflow
import Akita.CountRows

/-! I0798. Typed high factors use a linear expression in 25 bits.
The complement conditions are also linear. -/
namespace Akita.Q4Bucket
open Q4Words Q4Field Q4Overflow Q4Aux Finset
open scoped Q4Field
noncomputable section

abbrev BitId := Fin 25
abbrev Four := Fin 4
abbrev Key := BitId → Base
def bit (x : Base) := x=0 ∨ x=1
def lo (v : Key) (i : Bit) := v ⟨i.val,by omega⟩
def hi (v : Key) (i : Bit) := v ⟨16+i.val%4,by omega⟩
def typeBit (v : Key) := v 20
def test (v : Key) (j : Four) :=
  v ⟨16+j.val,by omega⟩+v ⟨21+j.val,by omega⟩-typeBit v
def key (v : Key) :=
  inc (Q4Aux.pack (lo v) 16+65536*Q4Aux.pack (hi v) 4)+inc (typeBit v)*mark
def valid (v : Key) := (∀ i, bit (v i)) ∧ ∀ j, test v j=0

/--
id: F6287
from: [I0798, F5885, F5917]
keywords: [Boolean, complement, narrow type, high digit]

The type bit alone controls all four upper digits when the
complement equations hold.
-/
theorem narrow (v : Key) (b : valid v) (h : typeBit v=0) : hi v=fun _ => 0 := by
  funext i
  let j : Four := ⟨i.val%4,by omega⟩
  let a : BitId := ⟨16+j.val,by omega⟩
  let c : BitId := ⟨21+j.val,by omega⟩
  have e : v a+v c=0 := (sub_eq_zero.mp (b.2 j)).trans h
  change v a=0
  rcases b.1 a with u|u
  · exact u
  have two : (1:Base)+1≠0 := by decide
  rcases b.1 c with w|w
  · rw [w,add_zero] at e
    exact e
  exact (two (by rwa [u,w] at e)).elim

/--
id: F6288
from: [I0798, F5885, F5919, F6287]
keywords: [word alphabet, high occurrence, linear factor, 25 bits]

Every valid code gives a typed cell of the old word table.
The type field is used directly as a coefficient of the marker.
-/
theorem typed (v : Key) (b : valid v) : ∃ a, key v=cell a := by
  have z (i) : v i*(v i-1)=0 := by rcases b.1 i with h|h <;> simp [h]
  obtain ⟨l,⟨hl,tl⟩,u⟩ := Q4Aux.binary (lo v) (fun _ => z _) 16
  obtain ⟨p,⟨hp,tp⟩,a⟩ := Q4Aux.binary (hi v) (fun _ => z _) 4
  norm_num at tl tp
  rcases (show bit (typeBit v) from b.1 20) with w|w
  · refine ⟨.inl ⟨l.toNat,by omega⟩,?_⟩
    have no : Q4Aux.pack (hi v) 4=0 := by simp [narrow v b w,Q4Aux.pack]
    rw [key,no,w,cell,code,← u]
    simp [hl]
  refine ⟨.inr ⟨(l+65536*p).toNat,by omega⟩,?_⟩
  have t : 0≤l+65536*p := by omega
  rw [key,w,cell,code,← u,← a]
  simp [t]

def digit (x i : ℕ) : Base := if x.testBit i then 1 else 0

/--
id: F6289
from: [I0798, F0897, F5885]
keywords: [binary packing, exact reconstruction, small integer, fixed width]

The same reconstruction identity applies to all limb widths
and both pieces of the high key.
-/
theorem pack (d x : ℕ) (h : d≤16) (b : x<2^d)
    (a : Bit → Base) (e : ∀ j : Bit, j.val<d → a j=digit x j.val) :
    Q4Aux.pack a d=x := by
  have t := congrArg (Nat.cast (R:=Base)) (CountRows.decode d x b)
  unfold Multiplicities.mass at t
  rw [Nat.cast_sum] at t
  refine Eq.trans (sum_congr rfl fun i hi => ?_) t
  have l := mem_range.mp hi
  rw [e _ (by dsimp; omega)]
  simp only [Nat.mod_eq_of_lt (show i<16 by omega),digit]
  split <;> simp

end
end Akita.Q4Bucket
