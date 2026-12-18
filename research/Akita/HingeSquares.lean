import Akita.UniversalGreedy

/-! I0676. Equality of second moments at a simultaneous tail minimum.
All arguments use only finite sums. -/
namespace Akita.HingeSquares
open Finset UniversalGreedy
variable {I : Type} [Fintype I]

noncomputable def H (a : I → ℝ) (l : ℝ) := ∑ i, hinge l (a i)
noncomputable def Q (a : I → ℝ) (l : ℝ) := ∑ i, hinge l (a i)^2

/--
id: F4642
from: [I0676, E04769]
keywords: [trapezoidal identity, squared hinge, finite levels, consecutive breakpoints]

Between two successive levels the change in squared excess is
exactly a positive multiple of the sum of endpoint excesses.
-/
theorem slab (a : I → ℝ) (l p : ℝ) (lp : l ≤ p) (gap : ∀ i, a i ≤ l ∨ p ≤ a i) :
    Q a l = Q a p + (p-l)*(H a l + H a p) := by
  unfold Q H hinge
  rw [← sum_add_distrib,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rcases gap i with lo|hi
  · rw [max_eq_right (sub_nonpos.mpr lo),max_eq_right (sub_nonpos.mpr (lo.trans lp))]
    ring
  · rw [max_eq_left (sub_nonneg.mpr (lp.trans hi)),max_eq_left (sub_nonneg.mpr hi)]
    ring

/--
id: F4643
from: [I0676, F4642, E04769]
keywords: [weak submajorization, discrete integration, equality case, finite induction]

If all hinge sums are ordered, so are the sums of squared hinges.
Equality at the base forces equality of every listed hinge sum
at or above the base when all larger values are included.
-/
theorem telescope (a b : I → ℝ) (le : weak a b) (s : Finset ℝ) (l : ℝ)
    (hi : ∀ p ∈ s, l < p) (ha : ∀ i, a i ≤ l ∨ a i ∈ s)
    (hb : ∀ i, b i ≤ l ∨ b i ∈ s) :
    Q a l ≤ Q b l ∧ (Q b l ≤ Q a l → ∀ t, t=l ∨ t ∈ s → H b t ≤ H a t) := by
  induction s using Finset.induction_on_min generalizing l with
  | empty =>
    have zero (x : I → ℝ) (h : ∀ i, x i ≤ l ∨ x i ∈ (∅ : Finset ℝ)) (i : I) :
        hinge l (x i) = 0 := max_eq_right (sub_nonpos.mpr (by simpa using h i))
    refine ⟨by simp [Q,zero a ha,zero b hb],?_⟩
    intro _ t ht
    have eq : t=l := by simpa using ht
    simp [eq,H,zero a ha,zero b hb]
  | insert p s sep ih =>
    have lp := hi p (mem_insert_self ..)
    have next (x : I → ℝ) (h : ∀ i, x i ≤ l ∨ x i ∈ insert p s) (i : I) :
        (x i ≤ p ∨ x i ∈ s) ∧ (x i ≤ l ∨ p ≤ x i) := by
      rcases h i with lo|mem
      · exact ⟨.inl (lo.trans lp.le),.inl lo⟩
      rcases mem_insert.mp mem with eq|hs
      · exact ⟨.inl eq.le,.inr eq.ge⟩
      exact ⟨.inr hs,.inr (sep _ hs).le⟩
    have sa := slab a l p lp.le fun i => (next a ha i).2
    have sb := slab b l p lp.le fun i => (next b hb i).2
    obtain ⟨q,eq⟩ := ih p sep (fun i => (next a ha i).1) (fun i => (next b hb i).1)
    have h1 : H a l ≤ H b l := le l
    have h2 : H a p ≤ H b p := le p
    have pos : 0 < p-l := sub_pos.mpr lp
    have cost := mul_le_mul_of_nonneg_left (add_le_add h1 h2) pos.le
    constructor
    · linarith only [sa,sb,q,cost]
    intro back t ht
    rcases ht with rfl|mem
    · by_contra! wrong
      have lt := mul_lt_mul_of_pos_left (add_lt_add_of_lt_of_le wrong h2) pos
      linarith only [sa,sb,q,back,lt]
    exact eq (by linarith only [sa,sb,cost,back]) t (mem_insert.mp mem)

/--
id: F4644
from: [I0676, F4643, E04768, E04769]
keywords: [strict convexity, moment equality, weak submajorization, all thresholds]

For nonnegative vectors ordered by all hinges, equality of squared
norms forces equality for every hinge, including negative thresholds.
-/
theorem squares (a b : I → ℝ) (xa : ∀ i, 0 ≤ a i) (xb : ∀ i, 0 ≤ b i) (le : weak a b) :
    (∑ i, a i^2) ≤ ∑ i, b i^2 ∧ ((∑ i, b i^2) ≤ ∑ i, a i^2 → weak b a) := by
  classical
  have base (x : I → ℝ) (h : ∀ i, 0 ≤ x i) : Q x 0 = ∑ i, x i^2 := by
    simp [Q,hinge,max_eq_left (h _)]
  have compare (t : ℝ) (ht : 0 ≤ t) :
      Q a 0 ≤ Q b 0 ∧ (Q b 0 ≤ Q a 0 → H b t ≤ H a t) := by
    let s := (insert t (univ.image a ∪ univ.image b)).filter fun p => 0 < p
    have fill (x : I → ℝ) (h : ∀ i, x i ∈ univ.image a ∪ univ.image b) (i : I) :
        x i ≤ 0 ∨ x i ∈ s := by
      rcases le_or_gt (x i) 0 with lo|hi
      · exact .inl lo
      exact .inr (mem_filter.mpr ⟨mem_insert_of_mem (h i),hi⟩)
    obtain ⟨q,eq⟩ := telescope a b le s 0 (fun _ h => (mem_filter.mp h).2)
      (fill a fun i => mem_union_left _ (mem_image_of_mem _ (mem_univ i)))
      (fill b fun i => mem_union_right _ (mem_image_of_mem _ (mem_univ i)))
    refine ⟨q,fun h => eq h t ?_⟩
    exact ht.eq_or_lt.imp Eq.symm fun pos => mem_filter.mpr ⟨mem_insert_self ..,pos⟩
  rw [← base a xa,← base b xb]
  refine ⟨(compare 0 le_rfl).1,?_⟩
  intro back t
  rcases le_total 0 t with pos|neg
  · exact (compare t pos).2 back
  have shift (x : I → ℝ) (h : ∀ i, 0 ≤ x i) : H x t = H x 0 - ∑ _i : I, t := by
    unfold H
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    simp [hinge,max_eq_left (h i),max_eq_left (sub_nonneg.mpr (neg.trans (h i)))]
  change H b t ≤ H a t
  rw [shift a xa,shift b xb]
  exact sub_le_sub_right ((compare 0 le_rfl).2 back) _

end Akita.HingeSquares
