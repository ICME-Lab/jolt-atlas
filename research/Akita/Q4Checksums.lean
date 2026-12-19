import Akita.Q4Reflect

/-! I0798. All low count tests and the two types of auxiliary
columns share the same second component of the guarded draw. -/
namespace Akita.Q4Checksums
open Q4Words Q4Field Q4Overflow Q4Reserve Q4Bucket Q4Recode BitColumns
  TaggedProducts Finset Q4Inventory
open scoped Q4Field
noncomputable section

abbrev Domain (q : Bool) := Fin (2^Q4Ranges.width q)
def pos (q : Bool) (i : Domain q) := binAddr q i.val
def bound (q : Bool) := if q then 25 else 26
variable (s : Source)
def arr (q : Bool) (j : Col) (i : Domain q) := s.bit j (pos q i)
def ordinary (r : E) :=
  ∀ j ∈ below, product (allCells.val.map (bits s j)) r=
    r^(1114112-s.ones j)*(r-1)^(s.ones j)
def upper (r : E) := ∀ q (j : Col), bound q≤j.val → Q4Reflect.matchesAt univ (arr s q j) r
def pass (r : E) := ordinary s r ∧ upper s r
def good := lower s ∧ binary s

/--
id: F6310
from: [I0798, F6274, F6293]
keywords: [two alphabets, reserved columns, binary coverage, count domain]

The auxiliary columns of the narrowed tree start one index
later. The hole at index 25 is the high product.
-/
theorem cover : binary s ↔
    ∀ q (j : Col), bound q≤j.val → ∀ i ∈ (univ : Finset (Domain q)), bit (arr s q j i) := by
  constructor
  · intro b q j h i _
    apply b
    cases q <;> exact h
  intro b j i h
  cases i with
  | inl i =>
    have e : pos false i=.inl i := congrArg Sum.inl (Fin.ext (Nat.mod_eq_of_lt i.isLt))
    have t := b false j h i (mem_univ _)
    rwa [arr,e] at t
  | inr i =>
    have e : pos true i=.inr i := congrArg Sum.inr (Fin.ext (Nat.mod_eq_of_lt i.isLt))
    have t := b true j h i (mem_univ _)
    rwa [arr,e] at t

/--
id: F6311
from: [I0798, F5546, F6308, F6310]
keywords: [ideal count columns, completeness, product tests]

Good columns pass for any value of the binary pole.
-/
theorem honest (h : good s) (r : E) : pass s r := by
  refine ⟨fun j hj => ?_,fun q j hj => Q4Reflect.passes _ _ ((cover s).mp h.2 q j hj) _⟩
  rw [h.1 j hj,Q4Words.layout.2.2.1]
  simp [advertised,product]

/--
id: F6312
from: [I0798, F5548, F6309, F6310]
keywords: [all count rows, common sample, exceptional set, 2^21]

Pick a false statement at the root of the count argument.
One spoiled column is enough. Their prices do not add.
-/
theorem bad (h : ¬good s) :
    ∃ u : Finset E, u.card≤2^21 ∧ ∀ r, pass s r → r ∈ u := by
  by_cases l : lower s
  · have no := mt (cover s).mpr (show ¬binary s from fun a => h ⟨l,a⟩)
    push Not at no
    obtain ⟨q,j,hj,i,hi,t⟩ := no
    obtain ⟨u,c,m⟩ := Q4Reflect.bad univ (arr s q j) (fun a => t (a i hi))
    refine ⟨u,c.trans ?_,fun r v => m r (v.2 q j hj)⟩
    rw [card_univ,Fintype.card_fin]
    cases q <;> decide
  unfold lower at l
  push Not at l
  obtain ⟨j,hj,ne⟩ := l
  obtain ⟨u,c,m⟩ := BitColumns.one ne
  have k := Q4Words.layout.2.2.1
  have cap : s.ones j≤allCells.card := (s.capacity j).trans k.ge
  rw [Multiset.card_map,advertised,Multiset.card_add,Multiset.card_replicate,
    Multiset.card_replicate,← card_def,Nat.sub_add_cancel cap,max_self,k] at c
  refine ⟨u,c.trans (by decide),fun r v => m r ?_⟩
  rw [v.1 j hj,k]
  simp [advertised,product]

end
end Akita.Q4Checksums
