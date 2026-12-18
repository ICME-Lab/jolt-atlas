import Akita.UniversalAtoms

/-! I0677. An order by all excesses is equivalent to domination
of weighted sums up to permutation. -/
namespace Akita.ProjectionOrder
open Finset UniversalGreedy
variable {I : Type} [Fintype I]

def ranks (x b : I → ℝ) := ∀ i j, x i < x j → b i ≤ b j
def against (a b : I → ℝ) :=
  ∀ x : I → ℝ, (∀ i, 0 ≤ x i) → ∃ σ : Equiv.Perm I, ∑ i, x i*a i ≤ ∑ i, x i*b (σ i)

/--
id: F4649
from: [I0677, F3811, E04773]
keywords: [threshold comparison, selected sum, order statistic, top subset]

On any upper set of b, hinge comparisons bound the sum on the
same subset of a. No ordering of a is needed.
-/
theorem selected (a b : I → ℝ) (le : weak a b) (s : Finset I)
    (top : ∀ i ∈ s, ∀ j, j ∉ s → b j ≤ b i) :
    ∑ i ∈ s, a i ≤ ∑ i ∈ s, b i := by
  rcases s.eq_empty_or_nonempty with rfl|ne
  · simp
  obtain ⟨k,hk,low⟩ := exists_min_image s b ne
  have h1 : ∑ i ∈ s, (a i-b k) ≤ ∑ i, hinge (b k) (a i) :=
    (sum_le_sum fun i _ => le_max_left (a i-b k) 0).trans
      (sum_le_sum_of_subset_of_nonneg (subset_univ s) fun _ _ _ => le_max_right _ _)
  have h2 : ∑ i, hinge (b k) (b i) = ∑ i ∈ s, (b i-b k) := by
    have sub : ∑ i ∈ s, hinge (b k) (b i) = ∑ i, hinge (b k) (b i) :=
      sum_subset (subset_univ s) fun j _ no => max_eq_right (sub_nonpos.mpr (top k hk j no))
    rw [← sub]
    exact sum_congr rfl fun i hi => max_eq_left (sub_nonneg.mpr (low i hi))
  have total := h1.trans ((le (b k)).trans_eq h2)
  rwa [sum_sub_distrib,sum_sub_distrib,sub_le_sub_iff_right] at total

/--
id: F4650
from: [I0677, E04773]
keywords: [sorting permutation, exchange, rearrangement, linear read]

Some permutation of b respects all strict comparisons in x.
-/
theorem sort (x b : I → ℝ) :
    ∃ σ : Equiv.Perm I, ranks x (fun i => b (σ i)) := by
  classical
  obtain ⟨σ,_,best⟩ := exists_max_image univ
    (fun σ : Equiv.Perm I => ∑ i, x i*b (σ i)) univ_nonempty
  refine ⟨σ,?_⟩
  intro i j lt
  by_contra! wrong
  have ne : j ≠ i := fun he => lt.ne (congrArg x he.symm)
  let τ := (Equiv.swap i j).trans σ
  have d : ∑ k, (x k*b (σ k) - x k*b (τ k)) =
      (x i-x j)*(b (σ i)-b (σ j)) := by
    calc
      _ = ∑ k, ((if k=i then x i*(b (σ i)-b (σ j)) else 0) +
        (if k=j then x j*(b (σ j)-b (σ i)) else 0)) := by
        refine sum_congr rfl fun k _ => ?_
        by_cases hi : k=i
        · subst k
          simp [τ,ne.symm]
          ring
        by_cases hj : k=j
        · subst k
          simp [τ,ne]
          ring
        simp [τ,Equiv.swap_apply_of_ne_of_ne hi hj,hi,hj]
      _ = _ := by simp [sum_add_distrib]; ring
  rw [sum_sub_distrib] at d
  have pos := sub_nonneg.mpr (best τ (mem_univ τ))
  exact (mul_neg_of_neg_of_pos (sub_neg.mpr lt) (sub_pos.mpr wrong)).not_ge
    (pos.trans_eq d)

/--
id: F4651
from: [I0677, F4642, F4643, F4649, E04773]
keywords: [layer cake, upper sets, nonnegative multiplier, weighted comparison]

Extract successive layers of x. Each layer tests one upper set of b.
-/
theorem layers (a b x : I → ℝ) (le : weak a b) (ord : ranks x b)
    (s : Finset ℝ) (l : ℝ) (hi : ∀ p ∈ s, l < p) (cover : ∀ i, x i ≤ l ∨ x i ∈ s) :
    ∑ i, hinge l (x i)*a i ≤ ∑ i, hinge l (x i)*b i := by
  induction s using Finset.induction_on_min generalizing l with
  | empty =>
    have h (i : I) : hinge l (x i) = 0 := max_eq_right (sub_nonpos.mpr (by simpa using cover i))
    simp [h]
  | insert p s above ih =>
    have lp := hi p (mem_insert_self ..)
    have next (i : I) : (x i ≤ p ∨ x i ∈ s) ∧ (x i ≤ l ∨ p ≤ x i) := by
      rcases cover i with lo|mem
      · exact ⟨.inl (lo.trans lp.le),.inl lo⟩
      rcases mem_insert.mp mem with eq|hs
      · exact ⟨.inl eq.le,.inr eq.ge⟩
      exact ⟨.inr hs,.inr (above _ hs).le⟩
    let u := univ.filter fun i => l < x i
    have top : ∀ i ∈ u, ∀ j, j ∉ u → b j ≤ b i := by
      intro i hi j no
      exact ord _ _ (lt_of_le_of_lt (le_of_not_gt fun h =>
        no (mem_filter.mpr ⟨mem_univ _,h⟩)) (mem_filter.mp hi).2)
    have peel (w : I → ℝ) : ∑ i, hinge l (x i)*w i =
        (∑ i, hinge p (x i)*w i) + (p-l)*∑ i ∈ u, w i := by
      unfold u
      rw [sum_filter,mul_sum,← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold hinge
      rcases (next i).2 with lo|high
      · rw [if_neg lo.not_gt,max_eq_right (sub_nonpos.mpr lo),
          max_eq_right (sub_nonpos.mpr (lo.trans lp.le))]
        ring
      · rw [if_pos (lt_of_lt_of_le lp high),max_eq_left (sub_nonneg.mpr (lp.le.trans high)),
          max_eq_left (sub_nonneg.mpr high)]
        ring
    rw [peel,peel]
    exact add_le_add (ih p above fun i => (next i).1)
      (mul_le_mul_of_nonneg_left (selected a b le u top) (sub_nonneg.mpr lp.le))

/--
id: F4652
from: [I0677, F4650, F4651, E04773]
keywords: [weak submajorization, permutation orbit, threshold indicator, weighted read]

All hinge tests are equivalent to weighted comparison up to a
permutation for each nonnegative multiplier.
-/
theorem criterion (a b : I → ℝ) : weak a b ↔ against a b := by
  classical
  constructor
  · intro le x nn
    obtain ⟨σ,ord⟩ := sort x b
    have perm : weak a (fun i => b (σ i)) := fun t =>
      (le t).trans_eq (Equiv.sum_comp σ (fun i => hinge t (b i))).symm
    let s := (univ.image x).filter fun p => 0 < p
    have h := layers a _ x perm ord s 0 (fun _ hp => (mem_filter.mp hp).2)
      (fun i => (le_or_gt (x i) 0).imp_right fun pos =>
        mem_filter.mpr ⟨mem_image_of_mem _ (mem_univ i),pos⟩)
    exact ⟨σ,by simpa [hinge,max_eq_left (nn _)] using h⟩
  · intro h t
    let x (i : I) : ℝ := if t < a i then 1 else 0
    obtain ⟨σ,win⟩ := h x (fun i => by unfold x; split <;> norm_num)
    have sub := sub_le_sub_right win (∑ i, x i*t)
    rw [← sum_sub_distrib,← sum_sub_distrib] at sub
    refine le_trans ?_ (sub.trans ?_)
    · refine sum_le_sum fun i _ => ?_
      unfold x hinge
      split_ifs with pos
      · simp [max_eq_left (sub_nonneg.mpr pos.le)]
      · simp [max_eq_right (sub_nonpos.mpr (le_of_not_gt pos))]
    apply le_trans _ (Equiv.sum_comp σ (fun i => hinge t (b i))).le
    refine sum_le_sum fun i _ => ?_
    unfold x hinge
    split <;> simp

noncomputable def align (x w : ℝ) := if w < 0 then -x else x

def orbit (x y : I → ℝ) := ∃ σ : Equiv.Perm I, ∀ i, |y (σ i)| = |x i|
def tests (a b : I → ℝ) :=
  ∀ x : I → ℝ, ∃ y, orbit x y ∧ |∑ i, x i*a i| ≤ |∑ i, y i*b i|

/--
id: F4653
from: [I0677, E04773]
keywords: [sign choice, aligned multiplier, absolute product]

Changing a multiplier's sign preserves magnitude and attains
the corresponding product with the absolute coefficient.
-/
theorem aligned (x w : ℝ) : |align x w| = |x| ∧ align x w * w = x*|w| := by
  unfold align
  split_ifs with neg
  · simp [abs_of_neg neg]
  · simp [abs_of_nonneg (le_of_not_gt neg)]

/--
id: F4654
from: [I0677, F4652, F4653, E04773]
keywords: [absolute projection, signed permutation, worst-case error, exact equivalence]

Ordering every excess of absolute errors is equivalent to domination
of every absolute read by some choice of signs and permutation.
-/
theorem signed (a b : I → ℝ) :
    weak (fun i => |a i|) (fun i => |b i|) ↔ tests a b := by
  rw [criterion]
  constructor
  · intro h x
    obtain ⟨σ,win⟩ := h (fun i => |x i|) (fun _ => abs_nonneg _)
    let y (j : I) := align |x (σ.symm j)| (b j)
    refine ⟨y,⟨σ,fun i => by simp [y,(aligned _ _).1]⟩,?_⟩
    calc
      _ ≤ ∑ i, |x i*a i| := abs_sum_le_sum_abs ..
      _ = ∑ i, |x i| * |a i| := by simp only [abs_mul]
      _ ≤ ∑ i, |x i| * |b (σ i)| := win
      _ = ∑ j, y j*b j := Fintype.sum_equiv σ _ _ fun i => by
        simp [y,(aligned _ _).2]
      _ ≤ _ := le_abs_self _
  · intro h x nn
    let z (i : I) := align (x i) (a i)
    obtain ⟨y,⟨σ,orb⟩,win⟩ := h z
    refine ⟨σ,?_⟩
    calc
      _ = ∑ i, z i*a i := sum_congr rfl fun i _ => (aligned _ _).2.symm
      _ ≤ _ := le_abs_self _
      _ ≤ _ := win
      _ ≤ ∑ j, |y j*b j| := abs_sum_le_sum_abs ..
      _ = _ := (Fintype.sum_equiv σ _ _ fun i => by
        rw [abs_mul,orb,show |z i| = |x i| from (aligned _ _).1,
          abs_of_nonneg (nn i)]).symm

/--
id: F4655
from: [I0677, F4654, E04772, E04773]
keywords: [permutation invariant input set, universal bound, signed projection]

All signed-permutation-invariant families inherit the bound,
without compactness or the existence of a global worst input.
-/
theorem robust (a b : I → ℝ) (P : (I → ℝ) → Prop) (H : ℝ)
    (closed : ∀ x y, P x → orbit x y → P y)
    (le : weak (fun i => |a i|) (fun i => |b i|))
    (bound : ∀ y, P y → |∑ i, y i*b i| ≤ H) :
    ∀ x, P x → |∑ i, x i*a i| ≤ H := by
  intro x hx
  obtain ⟨y,orb,h⟩ := (signed _ _).mp le x
  exact h.trans (bound _ (closed _ _ hx orb))

end Akita.ProjectionOrder
