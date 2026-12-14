import Akita.PairGrid
import Mathlib.Data.Fintype.Pi

/-! Use the binary expansion of a numeric digit itself as the committed
source. True table addresses may still need a separate linear read. -/

namespace Akita.BitCells

open Finset
abbrev Key := Fin 16
abbrev Lane := Fin 4
abbrev Width := Fin 5

def bits (d : Key) (i : Lane) := Nat.testBit d.val i.val
def combine (v : Lane → Bool) := ∑ i : Lane, 2 ^ i.val * (v i).toNat

/--
id: F0131
from: [I0035, I0038, I0073]
keywords: [4-bit lookup, Boolean cells, unused rows]

A width of zero designates an unused row. The zero extension,
the numeric interpretation and the width constraint agree.
-/
theorem binary : ∀ d : Key, combine (bits d) = d.val ∧ ∀ b : Width,
    (d.val < 2^b.val ↔ ∀ j : Lane, b.val ≤ j.val → bits d j = false) := by decide

/--
id: F0132
from: [I0073, F0131]
keywords: [4-bit lookup, Boolean cells, nibble encoding]

Every Boolean quadruple is the representation of exactly one nibble.
-/
theorem complete : Function.Bijective bits := by
  have h : Function.Injective bits := by
    intro i j he
    exact Fin.ext ((binary i).1.symm.trans ((congrArg combine he).trans (binary j).1))
  refine ⟨h, ?_⟩
  by_contra fail
  have low := Fintype.card_lt_of_injective_not_surjective bits h fail
  simp [Key, Lane] at low

variable {F : Type*} [Field F]

def cell (b : Bool) : F := if b then 1 else 0
def value (y : Lane → F) : F := ∑ j : Lane, (2:F) ^ j.val * y j

private theorem bool_of_zero (z : F) (h : z * (z - 1) = 0) :
    z = 0 ∨ z = 1 := by simpa only [mul_eq_zero, sub_eq_zero] using h

/--
id: F0133
from: [I0020, I0073, F0131, F0132]
keywords: [4-bit lookup, Boolean cells, numeric reconstruction]

Booleanity plus zero forbidden lanes suffices against arbitrary field
inputs. Numeric rows have no Hamming-mass constraint.
-/
theorem numeric (b : Width) (y : Lane → F) :
    ((∀ i, y i * (y i - 1) = 0) ∧ (∀ i, b.val ≤ i.val → y i = 0)) ↔
    ∃ d : Key, d.val < 2^b.val ∧ ∀ i, y i = cell (bits d i) := by
  classical
  constructor
  · rintro ⟨h,zero⟩
    obtain ⟨d,hd⟩ := complete.2 (fun i => decide (y i ≠ 0))
    refine ⟨d, ((binary d).2 b).mpr ?_, ?_⟩
    · intro i hi
      simp [hd,zero i hi]
    · intro i
      rcases bool_of_zero _ (h i) with e|e <;> simp [cell,hd,e]
  · rintro ⟨d,small,hd⟩
    constructor
    · intro i
      rw [hd]
      cases bits d i <;> simp [cell]
    · intro i hi
      simp [hd, ((binary d).2 b).mp small i hi, cell]

/--
id: F0134
from: [I0073, F0131]
keywords: [4-bit lookup, Boolean cells, linear projection]

Numeric projections can read four bit cells directly over the field.
-/
theorem linear (d : Key) : value (fun i => cell (bits d i) : Lane → F) = (d.val : F) := by
  have h := congrArg (fun n : ℕ => (n:F)) (binary d).1
  simp only [combine, Nat.cast_sum, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat] at h
  refine Eq.trans ?_ h
  refine sum_congr rfl fun i _ => ?_
  change (2:F)^i.val * cell (bits d i) = (2:F)^i.val * ((bits d i).toNat:F)
  cases bits d i <;> simp [cell]

variable {p : ℕ} [CharP F p] {I : Type*}

private theorem count (s : Finset I) (y : I → F)
    (h : ∀ i ∈ s, y i * (y i - 1) = 0) [DecidablePred fun i => y i ≠ 0] :
    (∑ i ∈ s, y i) = ((s.filter fun i => y i ≠ 0).card : F) := by
  rw [← sum_boole]
  refine sum_congr rfl fun i hi => ?_
  rcases bool_of_zero _ (h i hi) with e|e <;> simp [e]

/--
id: F0135
from: [I0020, I0073, F0133]
keywords: [4-bit lookup, Boolean cells, forbidden lanes]

Once the cells are Boolean, a single unweighted total enforces all
forbidden positions, including padding. The characteristic condition
prevents a count of p from disappearing.
-/
theorem forbidden (s : Finset I) (small : s.card < p) (y : I → F)
    (h : ∀ i ∈ s, y i * (y i - 1) = 0) :
    (∑ i ∈ s, y i) = 0 ↔ ∀ i ∈ s, y i = 0 := by
  classical
  constructor
  · intro hz
    have n := count s y h
    have c : (s.filter fun i => y i ≠ 0).card = 0 := by
      apply CharP.natCast_injOn_Iio F p (lt_of_le_of_lt (card_filter_le _ _) small)
        (lt_of_le_of_lt (Nat.zero_le _) small)
      rw [← n, hz, Nat.cast_zero]
    intro i hi
    by_contra ne
    have m : i ∈ s.filter fun i => y i ≠ 0 := mem_filter.mpr ⟨hi,ne⟩
    rw [card_eq_zero.mp c] at m
    exact notMem_empty _ m
  · exact sum_eq_zero

/--
id: F0136
from: [I0024, I0073, F0084]
keywords: [4-bit lookup, Boolean cells, one-hot address, LUT]

A live address with Hamming mass one selects exactly one of sixteen
entries. The same raw cells support an arbitrary public lookup.
-/
theorem address (hp : 16 < p) (y : Key → F)
    (h : ∀ j, y j * (y j - 1) = 0) (mass : ∑ j, y j = 1) :
    ∃ j, (∀ k, y k = if k = j then 1 else 0) ∧
      ∀ f : Key → F, ∑ i, f i * y i = f j := by
  classical
  have n := count univ y fun i _ => h i
  have c : (univ.filter fun i => y i ≠ 0).card = 1 := by
    apply CharP.natCast_injOn_Iio F p
    · have le : (univ.filter fun i => y i ≠ 0).card ≤ 16 := by
        simpa [Key] using card_filter_le univ (fun i => y i ≠ 0)
      exact lt_of_le_of_lt le hp
    · change 1 < p
      omega
    · rw [← n, mass, Nat.cast_one]
  obtain ⟨j,hj⟩ := card_eq_one.mp c
  have hot (k : Key) : y k = if k = j then 1 else 0 := by
    have nz : y k ≠ 0 ↔ k = j := by
      have e : k ∈ univ.filter (fun i => y i ≠ 0) ↔ k = j := by rw [hj, mem_singleton]
      simpa using e
    split
    next e => exact (bool_of_zero _ (h k)).resolve_left (nz.mpr e)
    next e => exact not_ne_iff.mp (mt nz.mp e)
  exact ⟨j, hot, fun f => by simp [hot]⟩

/--
id: F0137
from: [I0073, F0135]
keywords: [4-bit lookup, Boolean cells, modular wraparound]

A wrap in the forbidden count would allow p invalid cells.
-/
theorem wrap : (∑ _ : Fin p, (1:F)) = 0 := by simp

end Akita.BitCells
