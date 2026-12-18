import Akita.EdgeSpill
import Akita.EdgePacket

/-! I0720. A transposed row and its four virtual tails per block. -/
namespace Akita.WordRow
open CeilingEnergy EdgeSpill EdgeCell
open EdgeAddress (band high step)
open SharedDivisor (low)
open RoundTie (P)
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

abbrev Table := Fin 256 → Seven
def axes : Fin 256 × Fin 4 ≃ Fin 1024 := finProdFinEquiv
def select (g : Seven → Four) (t : Table) : Row :=
  fun i => g (t (axes.symm i).1) (axes.symm i).2
def fits (t : Table) := ∀ i, ordinary (t i)
def height (b u : ℤ) := b-8191-high u
def stem (d b u : ℤ) := d*(b-8191)+65536*(u-1-step u-16382*high u)-d/2
def heights (t : Table) : Plane :=
  fun i => (height (select base t i) (select upper t i) : ZMod P)
def tail (x : Row) (d : ℤ) (t : Table) : Plane :=
  fun i => (x i : ZMod P)-(stem d (select base t i) (select upper t i) : ZMod P)

/--
id: F5457
from: [I0715, I0720, F5455, E05167]
keywords: [row bound, transposed bases, upper addresses]

Range checks on all seven inputs per block suffice for both planes.
-/
theorem bounds (t : Table) (h : fits t) (i : Fin 1024) :
    low 16384 (select upper t i) ∧ low 16384 (select base t i) :=
  let p := EdgeSpill.safe _ (h (axes.symm i).1)
  ⟨p.1 _,p.2 _⟩

/--
id: F5458
from: [I0715, I0720, F5456, E05167]
keywords: [row packing, all preimages, seven inputs, four positions]

Any pair of 14-bit rows admits a seven-word table.
-/
theorem pack (u b : Row) (hu : ∀ i, low 16384 (u i)) (hb : ∀ i, low 16384 (b i)) :
    ∃ t : Table, fits t ∧ select upper t=u ∧ select base t=b := by
  choose t ht pu pb using fun a : Fin 256 =>
    EdgeSpill.encode (fun j => u (axes (a,j))) (fun j => b (axes (a,j)))
      (fun _ => hu _) (fun _ => hb _)
  refine ⟨t,ht,funext fun i => ?_,funext fun i => ?_⟩
  · simp [select,pu]
  · simp [select,pb]

/--
id: F5459
from: [I0715, I0720, F5342, F5343, F5349, E05167]
keywords: [mixed digits, signed field height, virtual low word, divisor cancellation]

At a fixed divisor, a single affine field read supplies the virtual word.
-/
theorem cancel (x d b u l : ℤ) (hd : band d) :
    value x d u l=(height b u : ZMod P) ↔ (l : ZMod P)=(x : ZMod P)-(stem d b u : ZMod P) := by
  have eq : EdgeAddress.rem d u l + height b u*d=stem d b u+l := by
    unfold EdgeAddress.rem EdgeAddress.offset height stem
    ring
  rw [value,div_eq_iff (scale d hd).2,← Int.cast_mul]
  have e := congrArg (Int.cast (R:=ZMod P)) eq
  simp only [Int.cast_add] at e
  constructor
  · intro h
    linear_combination -h - e
  · intro h
    linear_combination -h - e

/--
id: F5460
from: [I0715, I0720, F5459, E05167]
keywords: [row equivalence, virtual words, field heights, transpose]

The old current equation is equivalent to equality of the virtual tails.
-/
theorem row (x : Row) (d : ℤ) (t : Table) (l : Row) (hd : band d) :
    current x d (select upper t) l=heights t ↔ EdgeCell.cast l=tail x d t := by
  rw [funext_iff,funext_iff]
  exact forall_congr' fun _ => cancel _ _ _ _ _ hd

end
end Akita.WordRow
