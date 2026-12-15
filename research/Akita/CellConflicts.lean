import Akita.AxisScreen

/-! I0334. Pairwise incompatibility for one family of axis potentials.
Do not assume any particular fitting rule or precision of a fitted table. -/
namespace Akita.CellConflicts
open Finset
variable {A I K : Type*}

def gain (a b c d : ℤ) := max 0 (b+c-a-d)

def fits (s : Finset A) (a b c d : A → ℤ) (t u : ℤ) :=
  ∃ f g x y : A → ℤ,
    (∀ i ∈ s, a i ≤ f i+x i ∧ b i ≤ f i+y i ∧ c i ≤ g i+x i ∧ d i ≤ g i+y i) ∧
    (∑ i ∈ s, (f i+x i)) ≤ t ∧ (∑ i ∈ s, (g i+y i)) ≤ u

/--
id: F2347
from: [I0334, F2323, E02567]
keywords: [cross assignment, positive gain, cell conflict, dot product]

A crossed scalar assignment gains the negative product of the
two differences. The same identity adds across a group.
-/
theorem crossed (s : Finset A) (q r k l : A → ℤ) :
    gain (∑ i ∈ s, q i*k i) (∑ i ∈ s, q i*l i)
        (∑ i ∈ s, r i*k i) (∑ i ∈ s, r i*l i) =
      max 0 (-(∑ i ∈ s, (q i-r i)*(k i-l i))) := by
  unfold gain
  congr 1
  rw [← sum_add_distrib,← sum_sub_distrib,← sum_sub_distrib,← sum_neg_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F2348
from: [I0334, F2323, E02567, E02568]
keywords: [incompatibility, arbitrary groups, zero attention, shared axis]

Each diagonal score needs its own allowance. The two remaining
margins must cover all positive gains simultaneously.
-/
theorem necessary (s : Finset A) (a b c d : A → ℤ) (t u : ℤ)
    (h : fits s a b c d t u) :
    ∑ i ∈ s, a i ≤ t ∧ ∑ i ∈ s, d i ≤ u ∧
    ∑ i ∈ s, gain (a i) (b i) (c i) (d i) ≤ (t-∑ i ∈ s, a i)+(u-∑ i ∈ s, d i) := by
  obtain ⟨f,g,x,y,cover,left,right⟩ := h
  refine ⟨(sum_le_sum (fun i hi => (cover i hi).1)).trans left,
    (sum_le_sum (fun i hi => (cover i hi).2.2.2)).trans right,?_⟩
  calc
    _ ≤ ∑ i ∈ s, (f i+x i-a i+(g i+y i-d i)) := by
      apply sum_le_sum
      intro i hi
      obtain ⟨r1,r2,r3,r4⟩ := cover i hi
      unfold gain
      omega
    _ ≤ _ := by
      rw [sum_add_distrib,sum_sub_distrib,sum_sub_distrib]
      omega

/--
id: F2349
from: [I0334, E02568]
keywords: [integer split, budget allocation, positive gain]

An integer budget can pay for any integral portion of the total
gain without rounding losses.
-/
theorem allocate (s : Finset A) (h : A → ℤ) (n : ℤ)
    (pos : ∀ i ∈ s, 0 ≤ h i) (lo : 0 ≤ n) (hi : n ≤ ∑ i ∈ s, h i) :
    ∃ x : A → ℤ, (∀ i ∈ s, 0 ≤ x i ∧ x i ≤ h i) ∧ ∑ i ∈ s, x i=n := by
  classical
  induction s using Finset.induction_on generalizing n with
  | empty =>
    simp at hi
    exact ⟨fun _ => 0,by simp,by simpa using le_antisymm lo hi⟩
  | @insert a s ha ih =>
    rw [sum_insert ha] at hi
    have p := pos a (mem_insert_self _ _)
    have nn := fun i hi => pos i (mem_insert_of_mem hi)
    have bd := sum_nonneg nn
    obtain ⟨x,r,z⟩ := ih (n-min n (h a)) nn (by omega) (by omega)
    refine ⟨fun i => if i=a then min n (h a) else x i,?_,?_⟩
    · intro i hi
      rcases mem_insert.mp hi with h | h
      · subst i
        simp only [if_true]
        omega
      · simp only [if_neg (ne_of_mem_of_not_mem h ha)]
        exact r i h
    · simp only [sum_insert ha,if_true]
      rw [sum_congr (s₂:=s) (g:=x) rfl (fun i hi => if_neg (ne_of_mem_of_not_mem hi ha)),z]
      ring

/--
id: F2350
from: [I0334, F2348, F2349, E02568]
keywords: [sharp conflict, integer potentials, two cells, disjoint channel groups]

For two cells the aggregate test is exact even over the integers.
There is no assertion that all pairwise compatible cells can be
certified by the same potentials.
-/
theorem criterion (s : Finset A) (a b c d : A → ℤ) (t u : ℤ) :
    fits s a b c d t u ↔
    ∑ i ∈ s, a i ≤ t ∧ ∑ i ∈ s, d i ≤ u ∧
    ∑ i ∈ s, gain (a i) (b i) (c i) (d i) ≤ (t-∑ i ∈ s, a i)+(u-∑ i ∈ s, d i) := by
  refine ⟨necessary _ _ _ _ _ _ _,?_⟩
  rintro ⟨left,right,budget⟩
  let h := fun i => gain (a i) (b i) (c i) (d i)
  change ∑ i ∈ s, h i ≤ _ at budget
  have pos : ∀ i ∈ s, 0 ≤ h i := fun _ _ => le_max_left _ _
  have nn := sum_nonneg pos
  obtain ⟨x,charge,total⟩ := allocate s h (min (∑ i ∈ s, h i) (t-∑ i ∈ s, a i))
    pos (by omega) (min_le_left _ _)
  refine ⟨fun _ => 0,fun i => d i+h i-x i-b i,fun i => a i+x i,b,?_,?_,?_⟩
  · intro i hi
    obtain ⟨lo,hi⟩ := charge i hi
    have enough : b i+c i-a i-d i ≤ h i := le_max_right _ _
    dsimp only
    omega
  · simp only [zero_add,sum_add_distrib]
    omega
  · simp only [sub_add_cancel]
    rw [sum_sub_distrib,sum_add_distrib]
    omega

/--
id: F2351
from: [I0334, F2342, E02567]
keywords: [nested masks, crossed positives, threshold order, forbidden pattern]

Even without any coordinate restriction, one nested mask admitting
both cells must admit at least one of the two crossed comparisons.
-/
theorem nesting {a b x y : ℤ} (h : x ≤ a) (k : y ≤ b) : y ≤ a ∨ x ≤ b := by
  omega

/--
id: F2352
from: [I0334, F2348, E02567]
keywords: [clique cover, compatibility graph, omission upper bound]

A partition into classes of pairwise incompatible cells bounds the
cardinality of every admissible set by the number of classes.
-/
theorem classes (s : Finset I) (labels : Finset K) (c : I → K) (bad : I → I → Prop)
    (inside : ∀ i ∈ s, c i ∈ labels)
    (clash : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → c i=c j → bad i j)
    (accept : ∀ i ∈ s, ∀ j ∈ s, ¬bad i j) : s.card ≤ labels.card := by
  apply card_le_card_of_injOn c (fun i hi => inside i hi)
  intro i hi j hj eq
  by_contra ne
  exact accept i hi j hj (clash i hi j hj ne eq)

end Akita.CellConflicts
