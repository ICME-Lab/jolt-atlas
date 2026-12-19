import Akita.Q4Reserve

/-! I0798. Two independent implications of the count and linear
tests. No virtual direction word enters either one. -/
namespace Akita.Q4Recover
open Q4Words Q4Field Q4Overflow Q4Bucket Q4Early Q4Reserve Finset
open scoped Q4Field
noncomputable section

abbrev Axis := Limb ⊕ Four
def full (j : Limb) : Col := ⟨j.val,by omega⟩
def small (i : Cell) : SlotId := Q4Raw.idx i.val
variable (s : Source) (d : Data)
def check : Axis → Cell → Base
  | .inl j, i => d (full j) i-Q4Aux.pack (digits s (full j) i) (Q4Aux.width (full j))
  | .inr j, i => if i.val<64 then test (row s (small i)) j else 0
def rebuilt := ∀ j i, check s d j i=0
def typed := ∀ i, ∃ j, key (row s i)=cell j

/--
id: F6297
from: [I0798, F6293, F6296]
keywords: [Boolean columns, source bits, digit reads, key reads]

Every digit and every bit of an overflow key lies in the
independently checked upper count region.
-/
theorem boolean (b : binary s) :
    (∀ j i t, bit (digits s j i t)) ∧ (∀ i t, bit (row s i t)) := by
  have h (i : Need) : bit (Q4Reserve.read s i) := b _ _ (inside i)
  constructor
  · intro j i t
    rw [digits]
    split
    · apply h
    exact .inl rfl
  exact fun i t => h (.inr (i,t))

/--
id: F6298
from: [I0798, F5886, F6297]
keywords: [dictionary, independent membership, early premise, functional labels]

The first 29 linear arrays suffice together with the binary test
to recover the early premise, even on otherwise arbitrary sources.
-/
theorem dictionary (b : binary s) (r : rebuilt s d) :
    Bounded d ∧ ∀ g, Stable g d := by
  apply Q4Aux.early d (digits s)
  rintro (_|_) ⟨j,i,t⟩
  · by_cases h : j.val<29
    · simpa only [check,full,Q4Aux.test,Bool.false_eq_true,if_false,Q4Aux.rebuild,
        h,if_true] using r (.inl ⟨j.val,h⟩) i
    simp [Q4Aux.test,Q4Aux.rebuild,h]
  rcases (boolean s b).1 j i t with h|h <;> simp [Q4Aux.test,Q4Aux.digit,h]

/--
id: F6299
from: [I0798, F6288, F6297]
keywords: [all chunk keys, complement arrays, common coordinates, zero padding]

Only the low 64 sites of each of the four complementary arrays
are used. This covers the full count of possible chunks.
-/
theorem keys (b : binary s) (r : rebuilt s d) : typed s := by
  intro i
  refine Q4Bucket.typed _ ⟨(boolean s b).2 i,fun j => ?_⟩
  let x : Cell := ⟨i.val,by omega⟩
  have h : small x=i := Fin.ext (Nat.mod_eq_of_lt i.isLt)
  have t := r (.inr j) x
  rwa [check,if_pos (show x.val<64 from i.isLt),h] at t

def payload (v : SlotId → Addr) : Need → Base
  | .inl (j,i,t) => digit (d (full j) i).val t.val
  | .inr (i,t) => Q4Encode.write (v i) t

/--
id: F6300
from: [I0798, F6290, F6292, F6295, F6296]
keywords: [placement, completeness, typed source, physical readback]

Any 64 symbols can be encoded alongside the digits, with Boolean
padding and exact recovery of the original alphabet entries.
-/
theorem packed (v : SlotId → Addr) :
    binary (store s (payload d v)) ∧
    (∀ i, row (store s (payload d v)) i=Q4Encode.write (v i)) ∧
    (∀ i, key (row (store s (payload d v)) i)=cell (v i)) := by
  have h (i) : row (store s (payload d v)) i=Q4Encode.write (v i) := by
    funext t
    rw [row,(stored s _).1,payload]
  refine ⟨padded _ _ ?_,h,fun i => by rw [h,Q4Encode.read]⟩
  rintro (⟨j,i,t⟩|⟨i,t⟩)
  · rw [payload,digit]
    split <;> simp [bit]
  exact (Q4Encode.legal _).1 t

/--
id: F6301
from: [I0798, F6016, F6289, F6290, F6300]
keywords: [reconstruction, completeness, 33 arrays, original bounded table]

Every bounded old dictionary passes all 33 arrays with this
choice of auxiliary data, for any high list.
-/
theorem reconstruct (v : SlotId → Addr) (a : Bounded d) :
    rebuilt (store s (payload d v)) d := by
  rintro (j|j) i
  · let u := d (full j) i
    have h : u.val<2^(Q4Aux.width (full j)) := by
      by_cases lo : j.val<28
      · have k := Q4Raw.canonical (by decide) (a.1 (full j) lo i)
        rw [Q4Aux.width,if_pos (show (full j).val<28 from lo)]
        change (d (full j) i).val<65536
        unfold SharedDivisor.low Q4Digits.B at k
        omega
      have e : full j=28 := Fin.ext (show j.val=28 by omega)
      have k := Q4Raw.canonical (by decide) (a.2 i)
      change (d (full j) i).val<_
      rw [e]
      change (d 28 i).val<1024
      unfold SharedDivisor.low at k
      omega
    rw [check,sub_eq_zero,Q4Bucket.pack _ u.val (by unfold Q4Aux.width;split <;> decide) h]
    · exact (ZMod.natCast_zmod_val u).symm
    intro t _
    rw [digits,dif_pos (show (full j).val<29 from j.isLt),(stored s _).1,payload]
    rfl
  rw [check,(packed s d v).2.1]
  split
  · apply (Q4Encode.legal _).2
  rfl

end
end Akita.Q4Recover
