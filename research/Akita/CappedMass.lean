import Akita.CornerReads

/-! I0673. Exact integer row extrema for a total mass and unequal
coordinate caps. No independence assumption on partial sums. -/
namespace Akita.CappedMass
open Finset AxisGrid
variable {I : Type*} [Fintype I]

def row (u : I → ℤ) (M : ℤ) (x : I → ℤ) :=
  (∀ i, 0 ≤ x i ∧ x i ≤ u i) ∧ ∑ i, x i = M

def price (u w : I → ℤ) (M t : ℤ) := M*t + ∑ i, u i*max (w i-t) 0
def positive (w : I → ℤ) (i : I) := max (w i) 0

/--
id: F4616
from: [I0673, F0354, F0521, F2963, F2995, F4560, E04754, E04759]
keywords: [weighted order statistic, integer dual bound, capped simplex, upper envelope]

A threshold between the high and low weights prices any feasible
row. Its value can be checked on the registered coefficients.
-/
theorem upper (u w x : I → ℤ) (M t : ℤ) (h : row u M x) :
    dot x w ≤ price u w M t := by
  unfold dot price
  rw [← h.2,sum_mul,← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  have le := mul_le_mul_of_nonneg_left (le_max_left (w i-t) 0) (h.1 i).1
  have extra := mul_le_mul_of_nonneg_right (h.1 i).2 (le_max_right (w i-t) 0)
  linarith only [le,extra]

/--
id: F4617
from: [I0673, E04754, E04759]
keywords: [greedy filling, integral capacities, exchange condition, exact total]

There is a row for which any occupied coordinate has weight
at least that of any unsaturated coordinate. Ties are allowed.
-/
theorem fill (u w : I → ℤ) (M : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 ≤ M) (hi : M ≤ ∑ i, u i) :
    ∃ x, row u M x ∧ ∀ i j, 0 < x i → x j < u j → w j ≤ w i := by
  classical
  induction M, lo using Int.le_induction with
  | base =>
    exact ⟨fun _ => 0,⟨fun i => ⟨le_rfl,caps i⟩,by simp⟩,fun _ _ p => (lt_irrefl _ p).elim⟩
  | succ m _ ih =>
    obtain ⟨x,hx,order⟩ := ih (by omega)
    let S := univ.filter fun i => x i < u i
    have ne : S.Nonempty := by
      by_contra empty
      have all (i : I) : u i ≤ x i := le_of_not_gt fun e =>
        empty ⟨i,mem_filter.mpr ⟨mem_univ _,e⟩⟩
      have h := (sum_le_sum (s:=univ) fun i _ => all i).trans_eq hx.2
      omega
    obtain ⟨k,hk,top⟩ := exists_max_image S w ne
    have slack := (mem_filter.mp hk).2
    let y := fun i => x i + if i=k then 1 else 0
    refine ⟨y,⟨fun i => ?_,?_⟩,fun i j pos open' => ?_⟩
    · have h := hx.1 i
      unfold y
      split_ifs with eq
      · subst i
        omega
      · omega
    · simp [y,sum_add_distrib,hx.2]
    · have left : x j < u j := by unfold y at open'; split at open' <;> omega
      by_cases eq : i=k
      · rw [eq]
        exact top j (mem_filter.mpr ⟨mem_univ _,left⟩)
      · exact order _ _ (by simpa [y,eq] using pos) left

/--
id: F4618
from: [I0673, F4616, F4617, E04759]
keywords: [attained dual, minimum occupied level, optimal threshold, integer maximizer]

For positive mass the smallest occupied value prices the optimal
row exactly. The theorem constructs the two sides together.
-/
theorem attain (u w : I → ℤ) (M : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (hi : M ≤ ∑ i, u i) :
    ∃ x t, row u M x ∧ dot x w = price u w M t := by
  obtain ⟨x,hx,order⟩ := fill u w M caps lo.le hi
  let S := univ.filter fun i => 0 < x i
  have ne : S.Nonempty := by
    by_contra empty
    have all (i : I) : x i ≤ 0 := le_of_not_gt fun e =>
      empty ⟨i,mem_filter.mpr ⟨mem_univ _,e⟩⟩
    exact lo.not_ge (hx.2.symm.trans_le (sum_nonpos fun i _ => all i))
  obtain ⟨k,hk,low⟩ := exists_min_image S w ne
  have pos := (mem_filter.mp hk).2
  refine ⟨x,w k,hx,?_⟩
  unfold dot price
  rw [← hx.2,sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have a := hx.1 i
  rcases lt_trichotomy (w i) (w k) with lt|eq|gt
  · have zi : x i = 0 := by
      by_contra wrong
      exact lt.not_ge (low i (mem_filter.mpr ⟨mem_univ _,by omega⟩))
    rw [zi,max_eq_right (by omega)]
    ring
  · rw [eq,sub_self,max_self,mul_zero,add_zero]
  · have sat : x i = u i := by
      by_contra wrong
      exact gt.not_ge (order k i pos (by omega))
    rw [sat,max_eq_left (by omega)]
    ring

/--
id: F4619
from: [I0673, F4616, F4618, E04759]
keywords: [exact worst case, linear bound, feasibility certificate, integer mass]

A single threshold certificate is complete for a one-sided budget.
-/
theorem certificate (u w : I → ℤ) (M H : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (hi : M ≤ ∑ i, u i) :
    (∀ x, row u M x → dot x w ≤ H) ↔ ∃ t, price u w M t ≤ H := by
  constructor
  · intro h
    obtain ⟨x,t,hx,eq⟩ := attain u w M caps lo hi
    exact ⟨t,eq.symm.trans_le (h x hx)⟩
  · rintro ⟨t,ok⟩ x hx
    exact (upper _ _ _ _ _ hx).trans ok

/--
id: F4620
from: [I0673, F0521, F4560, E04754]
keywords: [partial accumulator, all summation orders, positive part, nonnegative activations]

Selecting all positive terms attains the worst upper partial sum.
-/
theorem partials (x w : I → ℤ) (H : ℤ) (nn : ∀ i, 0 ≤ x i) :
    (∀ s : Finset I, ∑ i ∈ s, x i*w i ≤ H) ↔ dot x (positive w) ≤ H := by
  classical
  constructor
  · intro h
    apply le_trans _ (h (univ.filter fun i => 0 ≤ w i))
    rw [sum_filter]
    refine sum_le_sum fun i _ => ?_
    unfold positive
    split
    · rw [max_eq_left (by omega)]
    · rw [max_eq_right (by omega),mul_zero]
  · intro h s
    apply le_trans _ h
    apply le_trans _ (sum_le_sum_of_subset_of_nonneg (subset_univ s)
      (fun i _ _ => mul_nonneg (nn i) (le_max_right (w i) 0)))
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (le_max_left _ _) (nn i)

/--
id: F4621
from: [I0673, F4619, F4620, E04754, E04757]
keywords: [overflow avoidance, asymmetric accumulator, signed register, hierarchical tiles]

Two thresholds give necessary and sufficient conditions for all
partial sums on every feasible row. The limits need not be symmetric.
-/
theorem safe (u w : I → ℤ) (M L H : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (hi : M ≤ ∑ i, u i) :
    (∀ x, row u M x → ∀ s : Finset I,
        -L ≤ ∑ i ∈ s, x i*w i ∧ ∑ i ∈ s, x i*w i ≤ H) ↔
      (∃ t, price u (positive w) M t ≤ H) ∧ (∃ t, price u (positive (-w)) M t ≤ L) := by
  rw [← certificate u _ M H caps lo hi,← certificate u _ M L caps lo hi]
  have rev (x : I → ℤ) (s : Finset I) :
      ∑ i ∈ s, x i*(-w) i ≤ L ↔ -L ≤ ∑ i ∈ s, x i*w i := by
    simp only [Pi.neg_apply,mul_neg,sum_neg_distrib]
    omega
  constructor
  · intro h
    exact ⟨fun x hx => (partials _ _ _ (fun i => (hx.1 i).1)).mp fun s => (h x hx s).2,
      fun x hx => (partials _ _ _ (fun i => (hx.1 i).1)).mp fun s =>
        (rev x s).mpr (h x hx s).1⟩
  · rintro ⟨p,q⟩ x hx s
    have nn := fun i => (hx.1 i).1
    exact ⟨(rev x s).mp ((partials x _ L nn).mpr (q x hx) s),
      (partials x _ H nn).mpr (p x hx) s⟩

end Akita.CappedMass
