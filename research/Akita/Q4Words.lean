import Akita.Q4Field
import Akita.Q4Early
import Akita.Q4Tape
import Akita.BitColumns

/-! I0785. Whole 4B range table, with no assumptions on the honest
packing of signed cells. Conditional on the common early source. -/
namespace Akita.Q4Words
open Q4Field Q4Early Q4Tape Suffix Finset BitColumns TaggedProducts
open scoped Q4Field
noncomputable section
abbrev Site := Fin 4096 × Fin 1024 × Fin 512
abbrev Addr := Fin 65536 ⊕ Fin 1048576
abbrev Col := Fin 32

def wide (i : Site) := decide (3069 ≤ i.1.val)
def cap (b : Bool) : ℤ := if b then 1048576 else 65536
def cell : Addr → E
  | .inl v => code false v.val
  | .inr v => code true v.val
def power (j : Col) := 2^j.val
-- Keep conversion checking independent of the enumerations.
def enumeration (A : Type) [Fintype A] := Classical.choose (show ∃ s : Finset A, s=univ from ⟨univ,rfl⟩)
def allCells : Finset Addr := enumeration Addr
def allWords : Finset Site := enumeration Site
def planes : Finset Col := univ

structure Source where
  word : Site → Base
  bit : Col → Addr → Base
  ones : Col → ℕ
  capacity : ∀ j, ones j ≤ 1114112
  mass : ∑ j, power j * ones j=2^31

def bits (z : Source) (j : Col) (a : Addr) := inc (z.bit j a)
def bag (z : Source) := allWords.val.map fun i => code (wide i) (z.word i)
def valid (z : Source) := ∀ i, Lift (cap (wide i)) (z.word i)
def agree (z : Source) :=
  (∀ j ∈ planes, allCells.val.map (bits z j)=advertised allCells.card (z.ones j)) ∧
    bag z=active planes allCells cell (bits z) power

def passes (z : Source) (x : E × E) :=
  (∀ j ∈ planes, product (allCells.val.map (bits z j)) x.2 =
    x.2^(allCells.card-z.ones j)*(x.2-1)^z.ones j) ∧
  product (bag z) x.1 =
    ∏ j ∈ planes, (∏ a ∈ allCells, (1+(x.1-cell a-1)*bits z j a))^power j

/--
id: F5920
from: [I0785, O0418]
keywords: [finite enumeration, cardinality, range words, two alphabets]

The chosen sets are the full cubes. No list of two billion elements
needs to be materialized in order to check the size.
-/
theorem layout :
    (∀ a, a ∈ allCells) ∧ (∀ i, i ∈ allWords) ∧
      allCells.card=1114112 ∧ allWords.card=2^31 := by
  have e (A : Type) [Fintype A] : enumeration A=univ :=
    Classical.choose_spec (show ∃ s : Finset A, s=univ from ⟨univ,rfl⟩)
  rw [allCells,allWords,e,e]
  refine ⟨mem_univ,mem_univ,?_,?_⟩
  · simp only [card_univ,Fintype.card_sum,Fintype.card_fin]
  · simp only [card_univ,Fintype.card_prod,Fintype.card_fin]
    decide

/--
id: F5921
from: [I0785, F5919, O0418]
keywords: [word sites, cardinality, type separation, admissible value]

Recover a short or wide integer from a dictionary address. Both
tables include every key exactly as in the count comparison.
-/
theorem table (b : Bool) (x : Base) (i : Addr) (h : code b x=cell i) :
    Lift (cap b) x := by
  cases i with
  | inl j =>
    obtain ⟨rfl,rfl⟩ := separate.mp h
    exact ⟨j.val,by unfold SharedDivisor.low cap; simp,by simp⟩
  | inr j =>
    obtain ⟨rfl,rfl⟩ := separate.mp h
    exact ⟨j.val,by unfold SharedDivisor.low cap; simp,by simp⟩

/--
id: F5922
from: [I0785, F5546, F5917, F5920, F5921]
keywords: [true range product, arbitrary signed source, global membership, bit columns]

Formal equality gives every word range and the literal base-field
bit predicate on the committed counts, including padding addresses.
-/
theorem decode (z : Source) (h : agree z) :
    valid z ∧ ∀ j a, z.bit j a=0 ∨ z.bit j a=1 := by
  constructor
  · intro i
    have useWord : code (wide i) (z.word i) ∈ bag z :=
      Multiset.mem_map_of_mem (fun j : Site => code (wide j) (z.word j))
        (Finset.mem_val.mpr (layout.2.1 i))
    rw [h.2,active] at useWord
    obtain ⟨j,_,m⟩ := Multiset.mem_sum.mp useWord
    obtain ⟨a,_,e⟩ := Multiset.mem_map.mp (Multiset.mem_nsmul.mp m).2
    exact table _ _ a e.symm
  · intro j a
    have t := (column allCells cell (bits z j) _ (h.1 j (mem_univ j)) 0 0).2.1 a (layout.1 a)
    rcases t with u|u
    · exact Or.inl (constants.1 (u.trans (map_zero inc).symm))
    · exact Or.inr (constants.1 (u.trans (map_one inc).symm))

/--
id: F5923
from: [I0785, F5549, F5922, F5916]
keywords: [monic range, quadratic field, simultaneous columns, first comparison]

No extra count-column factor and no extra word-tree factor. The
source is fixed before the joint two-element sample.
-/
theorem risk (z : Source) (bad : ¬valid z) (s : Finset (E × E))
    (accept : ∀ x ∈ s, passes z x) : bound (Q E) (2^31) s := by
  have count := layout.2.2.1
  have size : (bag z).card=2^31 := (Multiset.card_map ..).trans layout.2.2.2
  have h := BitColumns.risk planes allCells cell (bits z) power z.ones (bag z)
    (fun j _ => (z.capacity j).trans count.ge) (z.mass.trans size.symm)
    (fun y => bad (decode z y).1) s (fun x h => (accept x h).1) (fun x h => (accept x h).2)
  rw [count,size,show max 1114112 (2^31)=2^31 by decide] at h
  unfold bound Q
  rw [Fintype.card_prod,← mul_assoc]
  exact Nat.mul_le_mul_right _ h

variable {Ω : Type*} [Fintype Ω] {P R : Ω → Prop}
def Early (P R : Ω → Prop) :=
  ∃ x : Draw Ω (E × E), ∀ w, ∃ z : Source, ∀ a,
    (P (x.put w a) → passes z a) ∧ (valid z → R (x.put w a))

/--
id: F5924
from: [I0785, I0784, F5891, F5923]
keywords: [joint range test, fixed source, backward implication, conditional interactive error]

The critical order is that z, including the virtual rows, precedes a.
The work predicate has already succeeded in this experiment.
-/
theorem Early.cost (t : Early P R) : Cost (Q E) (2^31) P R := by
  obtain ⟨x,f⟩ := t
  apply exchange x
  intro w s h
  obtain ⟨z,g⟩ := f w
  by_cases yes : valid z
  · have empty : s=∅ := eq_empty_of_forall_notMem
      fun a ha => (h a ha).2 ((g a).2 yes)
    simp [bound,empty]
  exact risk z yes s (fun a ha => (g a).1 (h a ha).1)

def ext (j : Fin 32) (i : Cell) : Site :=
  (1945,⟨32*j.val+i.val/512,by omega⟩,⟨i.val%512,by omega⟩)

/--
id: F5925
from: [I0784, I0785, F5879, F5881, F5922]
keywords: [EXT plane, virtual complement, signed table, post-range stability]

Decode EXT from plane 1945, including the virtual last slice.
The implication runs from membership to stability.
-/
theorem after (z : Source) (d : Data) (h : valid z)
    (raw : ∀ j : Fin 32, j.val<29 → ∀ i, z.word (ext j i)=d j i)
    (virt : ∀ i, z.word (ext 29 i)=1023-d 28 i) :
    Bounded d ∧ ∀ r, Stable r d := by
  have ok (j i) : Lift 65536 (z.word (ext j i)) := h (ext j i)
  have bound := afterRange d (fun j hj i => raw j hj i ▸ ok j i)
    (fun i => virt i ▸ ok 29 i)
  exact ⟨bound,fun r => functional _ _ bound⟩

end
end Akita.Q4Words
