import Akita.Q4Axes

/-! I0801. Decode the physical cell and key in digit_end. -/
namespace Akita.Q4CountIndex
open Q4Field Q4Raw Q4Words Q4Linear Q4Inventory Q4Ranges Q4Store Q4Packing
open scoped Q4Field
noncomputable section

def top (q : Bool) := if q then 6 else 2
abbrev Strip (q : Bool) := Fin (2^top q)
variable (q : Bool)
def plane (p : Strip q) : Plane := idx ((if q then 1950 else 1946)+p.val)
def offset (p : Strip q) (t : Pos) (k : Lane) := 524288*p.val+(512*t.val+k.val)
def slot (n : ℕ) := (idx (n/2^width q) : Col)
def row (n : ℕ) := binAddr q (n%2^width q)
def markAt : E := if q then mark else 0
def bank (p : Strip q) := (524288*p.val)%2^width q
def time (t : Pos) := (512*t.val)%2^width q

variable (p : Strip q) (t : Pos) (k : Lane)

/--
id: F6376
from: [I0801, F6274, F6351, F6374]
keywords: [binary operation bit, numeric leaf, alphabet address, column]

Each low address selects the same column and key at both
values of the last Boolean coordinate.
-/
theorem address (b : Bool) :
    label q ((if b then 2^(19+top q) else 0)+offset q p t k)=
      (b,slot q (offset q p t k),row q (offset q p t k)) := by
  have h : p.val<2^top q := p.isLt
  unfold row
  rw [← Q4Inventory.offset q b _ _ (Nat.mod_lt _ (by positivity))]
  apply congrArg (label q)
  cases q <;> cases b <;>
    norm_num [Q4Inventory.code,width,slot,top,offset,idx,Strip] at * <;> omega

/--
id: F6377
from: [I0801, F6351, F6352, F6376]
keywords: [count index, physical plane, time axis, both alphabets]

The raw cells live at planes 1946+p or 1950+p. No bias or
operation-specific copy enters the address.
-/
theorem physical :
    index (slot q (offset q p t k),row q (offset q p t k))=(plane q p,t,k) := by
  have h : p.val<2^top q := p.isLt
  have n : number (slot q (offset q p t k),row q (offset q p t k))=
      (if q then 2097152 else 0)+offset q p t k := by
    cases q <;>
      norm_num [number,slot,row,binAddr,width,top,offset,idx,Strip] at * <;> omega
  unfold index
  rw [n]
  simp only [plane,offset,idx]
  cases q <;> apply Prod.ext <;> try apply Prod.ext
  all_goals apply Fin.ext
  all_goals (norm_num [Strip,top] at *; omega)

/--
id: F6378
from: [I0801, F5919, F6376]
keywords: [column wraps, low time, key lane, marked alphabet]

After stripping the column index, the key separates additively.
The narrow tree retains seven bits of time and no plane bits.
The wide tree retains all time bits and one plane bit.
-/
theorem key :
    cell (row q (offset q p t k))=markAt q+(bank q p:E)+time q t+k.val := by
  have e : (offset q p t k)%2^width q=bank q p+time q t+k.val := by
    cases q <;> norm_num [offset,width,bank,time] <;> omega
  have v : cell (row q (offset q p t k))=
      ((offset q p t k%2^width q:ℕ):E)+markAt q := by
    cases q <;> simp only [row,binAddr,Bool.false_eq_true,if_false,if_true,cell,
      Q4Field.code,idx,map_natCast,markAt]
    · rw [show (65536:ℕ)=2^width false by rfl,Nat.mod_mod]
    rw [show (1048576:ℕ)=2^width true by rfl,Nat.mod_mod]
  rw [v,e,Nat.cast_add,Nat.cast_add]
  ring

/--
id: F6379
from: [I0801, F6355, F6377]
keywords: [same cell, signed bit, physical source, tag]

Price the same physical field entry whether or not it is a bit.
-/
theorem entry (s : Source) (x : Raw) :
    bits (put s x) (slot q (offset q p t k)) (row q (offset q p t k))=
      Q4Low.source x (plane q p,t,k) := by
  simp only [bits,put,Q4Store.get,physical]
  rfl

end
end Akita.Q4CountIndex
