import Akita.Sparse
import Akita.Residue
import Akita.LowProjection

/-! I0157. Encode signed upper words by column with a zero or strict
majority default. The original low words and range hypotheses stay fixed. -/
namespace Akita.ChannelDefaults
open Finset

variable {I J K F : Type*} [Fintype I]
  {x y : I → ℤ} {d e : ℤ}

def exceptAt (x : I → ℤ) (d : ℤ) : Finset I := univ.filter (fun i => x i ≠ d)

def valid (x : I → ℤ) (d : ℤ) : Prop :=
  |d| ≤ 127 ∧ (d = 0 ∨ 2 * (exceptAt x d).card < Fintype.card I)

section
variable [DecidableEq I]

def reads (x y : I → ℤ) (d e : ℤ) : Prop :=
  |e-d| ≤ 127 ∧ ∀ i ∈ exceptAt x d ∪ exceptAt y e, |y i - x i| ≤ 127

/--
id: F0764
from: [I0157]
keywords: [signed high limb, support, sparse correction]

For a nonzero default the positions different from the default and those different from zero together cover all rows.
-/
theorem cover (h : d ≠ 0) :
    Fintype.card I ≤ (exceptAt x d).card + (exceptAt x 0).card := by
  have all : univ ⊆ exceptAt x d ∪ exceptAt x 0 := by
    intro i _
    by_cases b : x i = d
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _, b.trans_ne h⟩)
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _, b⟩)
  have z := (card_le_card all).trans (card_union_le _ _)
  rwa [card_univ] at z

/--
id: F0765
from: [I0157, F0764]
keywords: [strict majority, sparse representation, record count]

Even charging one record per nonzero default, the exception count of a valid channel is no larger than its original nonzero count.
-/
theorem count (hx : valid x d) :
    (exceptAt x d).card + (if d = 0 then 0 else 1) ≤ (exceptAt x 0).card := by
  by_cases h : d = 0
  · simp [h]
  · have := cover (x := x) h
    have := hx.2.resolve_left h
    rw [if_neg h]
    omega

/--
id: F0766
from: [I0157]
keywords: [majority intersection, outlier channels, adjacent states]

Nonzero valid defaults in two columns of the same height occur together on at least one row.
-/
theorem overlap (hx : valid x d) (hy : valid y e) (hd : d ≠ 0) (he : e ≠ 0) :
    ∃ i, x i = d ∧ y i = e := by
  by_contra no
  have all : univ ⊆ exceptAt x d ∪ exceptAt y e := by
    intro i _
    by_cases b : x i = d
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _, fun h => no ⟨i,b,h⟩⟩)
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _, b⟩)
  have z := (card_le_card all).trans (card_union_le _ _)
  rw [card_univ] at z
  have a := hx.2.resolve_left hd
  have b := hy.2.resolve_left he
  omega

/--
id: F0767
from: [I0157, F0766]
keywords: [residual stream, exact bounds, union of exceptions, high difference]

Testing the two defaults and all positions in the union of their exceptions is equivalent to testing every position.
-/
theorem exactCheck (hx : valid x d) (hy : valid y e) :
    reads x y d e ↔ ∀ i, |y i - x i| ≤ 127 := by
  constructor
  · intro h i
    by_cases b : i ∈ exceptAt x d ∪ exceptAt y e
    · exact h.2 i b
    · simp [exceptAt] at b
      simpa [b.1, b.2] using h.1
  · intro h
    refine ⟨?_, fun i _ => h i⟩
    by_cases hd : d = 0
    · simpa [hd] using hy.1
    by_cases he : e = 0
    · simpa [he] using hx.1
    obtain ⟨i,hi,hj⟩ := overlap hx hy hd he
    simpa [hi,hj] using h i

/--
id: F0768
from: [I0157, F0670, F0767]
keywords: [residual update, signed 24-bit range, sparse correction]

The compressed check and valid low codes imply the original signed integer update bound at every position.
-/
theorem update (hx : valid x d) (hy : valid y e) (r : reads x y d e) (i : I)
    (a b : ℤ) (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536) :
    |Residue.value b (y i) - Residue.value a (x i)| ≤ 8388607 :=
  Residue.delta a b _ _ ha hb ((exactCheck hx hy).mp r i)

/--
id: F0769
from: [I0157]
keywords: [majority threshold, boundary case, cancellation counterexample]

At exactly half the positions, disjoint defaults can disagree by 254 even though every actual update of the high word is at most 127.
-/
theorem tie :
    let a : Bool → ℤ := fun i => if i then 0 else -127
    let b : Bool → ℤ := fun i => if i then 127 else 0
    (exceptAt a (-127)).card = 1 ∧ (exceptAt b 127).card = 1 ∧
    (∀ i, |b i - a i| ≤ 127) ∧ ¬ reads a b (-127) 127 := by
  unfold reads
  decide

end

/--
id: F0770
from: [I0157]
keywords: [signed high limb, bit width, difference bound]

Subtracting two legal high words fits signed nine bits. A legal pair can exceed the negative limit of a signed byte.
-/
theorem difference (a d : ℤ) (ha : |a| ≤ 127) (hd : |d| ≤ 127) :
    |a-d| ≤ 254 ∧ (-(127:ℤ)-127) < -128 := by
  rw [abs_le] at ha hd ⊢
  omega

variable [Fintype J] [DecidableEq J] [CommRing F]

/--
id: F0771
from: [I0157, F0069]
keywords: [sparse dictionary coding, grouped linear evaluation, zero exception]

Use a public dictionary and the sum of row coefficients for each distinct exception value to recover a single column read.
-/
theorem grouped (key : I → J) (u : I → F) (dict : J → ℤ) (d : ℤ) :
    (∑ i, u i * (dict (key i) : F)) = (∑ i, u i) * (d:F) +
      ∑ j with dict j ≠ d, (∑ i with key i = j, u i) * ((dict j:F) - (d:F)) := by
  have g := Sparse.grouped key u (fun j => (dict j : F) - (d:F))
  simp only [Fold.response, smul_eq_mul, Function.comp_apply] at g
  have skip : (∑ j with dict j ≠ d, (∑ i with key i = j, u i) * ((dict j:F) - (d:F))) =
      ∑ j, (∑ i with key i = j, u i) * ((dict j:F) - (d:F)) := by
    rw [sum_filter]
    exact sum_congr rfl fun j _ => by by_cases h : dict j = d <;> simp [h]
  rw [skip, ← g, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0772
from: [I0157, F0771]
keywords: [separable read, time projection, channel projection, sparse correction]

One grouped read per channel suffices for the original separable projection over any commutative ring, even when the row weights do not sum to one.
-/
theorem plane [Fintype K] (key : K → I → J) (u : I → F) (v : K → F)
    (dict : K → J → ℤ) (d : K → ℤ) :
    (∑ i, u i * ∑ k, v k * (dict k (key k i) : F)) =
      ∑ k, v k * ((∑ i, u i) * (d k : F) +
        ∑ j with dict k j ≠ d k, (∑ i with key k i = j, u i) * ((dict k j:F) - (d k:F))) := by
  simp_rw [← grouped (key _) u (dict _) (d _)]
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun k _ => sum_congr rfl fun i _ => by ring

end Akita.ChannelDefaults
