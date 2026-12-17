import Akita.LaneBudget

/-! I0607. Finite counting for selected gate attempts. Index each list
by the next new attempt, with a failed dummy on paths that stop early. -/
namespace Akita.WorkPasses
open Finset Suffix TwoOwners
noncomputable section
variable {Ω H : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype H] [DecidableEq H]

def passes (P : ℕ → Finset Ω) (t : ℕ) (x : Ω) : ℕ :=
  ∑ i ∈ range t, if x ∈ P i then 1 else 0

def first (P : ℕ → Finset Ω) (t : ℕ) : Finset Ω :=
  univ.filter fun x => ∀ i < t, x ∈ P i

structure Attempts (P : ℕ → Finset Ω) (view : ℕ → Ω → H) (n : ℕ) : Prop where
  past : ∀ i j, i < j → j < n → ∀ x ∈ P i, ∀ y, view j y = view j x → y ∈ P i
  rate : ∀ j < n, ∀ h, ((P j).filter (fun x => view j x = h)).card * 4 ≤
    1 * (univ.filter (fun x => view j x = h)).card

variable {P : ℕ → Finset Ω} {view : ℕ → Ω → H} {n : ℕ}

omit [DecidableEq Ω] in
/--
id: F4069
from: [I0607]
keywords: [predictable weight, finite probability, history, conditional rate]

At a fresh two-bit gate one may weight the successes by any
nonnegative integer fixed by the preceding history.
-/
theorem predictable (A : Attempts P view n) (j : ℕ) (jn : j < n)
    (w : Ω → ℕ) (fixed : ∀ x y, view j y = view j x → w y = w x) :
    (∑ x ∈ P j, w x) * 4 ≤ ∑ x, w x := by
  rw [← sum_fiberwise (P j) (view j) w, ← sum_fiberwise univ (view j) w, sum_mul]
  refine sum_le_sum fun h _ => ?_
  by_cases pos : ∃ x, view j x = h
  · obtain ⟨x,rfl⟩ := pos
    have same (s : Finset Ω) :
        ∑ y ∈ s.filter (fun y => view j y = view j x), w y =
        (s.filter fun y => view j y = view j x).card * w x := by
      calc
        _ = ∑ _y ∈ s.filter (fun y => view j y = view j x), w x :=
          sum_congr rfl fun y hy => fixed x y (mem_filter.mp hy).2
        _ = _ := by simp
    rw [same, same, mul_right_comm]
    exact Nat.mul_le_mul_right _ (by simpa using A.rate j jn (view j x))
  · push Not at pos
    simp [pos]

/--
id: F4070
from: [I0607, F4069]
keywords: [exponential moment, optional stopping, adaptive work, pass count]

A success doubles the current weight. Even if attempts are selected
adaptively or stopped, its mean grows by at most a factor of 5/4.
-/
theorem moment (A : Attempts P view n) (t : ℕ) (tn : t ≤ n) :
    (∑ x, 2 ^ passes P t x) * 4^t ≤ 5^t * Fintype.card Ω := by
  induction t with
  | zero => simp [passes]
  | succ t ih =>
    have old := ih (by omega)
    have paid := predictable A t tn (fun x => 2 ^ passes P t x) (by
      intro x y eq
      apply congrArg (fun z : ℕ => (2:ℕ) ^ z)
      unfold passes
      refine sum_congr rfl fun i hi => ?_
      have same : y ∈ P i ↔ x ∈ P i :=
        ⟨fun yp => A.past i t (mem_range.mp hi) tn y yp x eq.symm,
         fun xp => A.past i t (mem_range.mp hi) tn x xp y eq⟩
      simp only [same])
    have step : (∑ x, 2 ^ passes P (t+1) x) =
        (∑ x, 2 ^ passes P t x) + ∑ x ∈ P t, 2 ^ passes P t x := by
      rw [← show (univ.filter fun x => x ∈ P t) = P t by ext; simp, sum_filter, ← sum_add_distrib]
      refine sum_congr rfl fun x _ => ?_
      unfold passes
      rw [sum_range_succ]
      by_cases e : x ∈ P t <;> simp [e, pow_succ, mul_two]
    rw [step, pow_succ 4, pow_succ 5]
    calc
      _ = ((∑ x, 2 ^ passes P t x) * 4 + (∑ x ∈ P t, 2 ^ passes P t x) * 4) * 4^t := by ring
      _ ≤ _ := (Nat.mul_le_mul_right _ (Nat.add_le_add_left paid _)).trans (by
        convert Nat.mul_le_mul_left 5 old using 1 <;> ring)

/--
id: F4071
from: [I0607, F4070]
keywords: [adaptive success tail, exponential Markov inequality, finite counting]

Bound the probability of at least k successes in the first n
selected attempts, including dummy trials after termination.
-/
theorem many (A : Attempts P view n) (k : ℕ) :
    bound (2^k * 4^n) (5^n) (univ.filter fun x => k ≤ passes P n x) := by
  unfold bound
  rw [← mul_assoc]
  refine le_trans (Nat.mul_le_mul_right _ ?_) (moment A n le_rfl)
  calc
    _ = ∑ _x ∈ univ.filter (fun x => k ≤ passes P n x), 2^k := by simp
    _ ≤ _ := (sum_le_sum (s:=univ.filter (fun x => k ≤ passes P n x)) (g:=fun x => 2 ^ passes P n x)
      fun _ hx => Nat.pow_le_pow_right (by decide) (mem_filter.mp hx).2).trans
        (sum_le_sum_of_subset (filter_subset _ _))

/--
id: F4072
from: [I0607, F4037]
keywords: [untouched addresses, fresh successes, verifier completion, conditional rate]

The first t untouched gates all pass with probability at most 4⁻ᵗ.
The ordering can depend on earlier answers.
-/
theorem uninterrupted (A : Attempts P view n) (t : ℕ) (tn : t ≤ n) :
    bound (4^t) 1 (first P t) := by
  induction t with
  | zero => simp [first,bound]
  | succ t ih =>
    have past : ∀ x ∈ first P t, ∀ y, view t y = view t x → y ∈ first P t := by
      intro x hx y eq
      exact mem_filter.mpr ⟨mem_univ _,fun i hi =>
        A.past i t hi tn x ((mem_filter.mp hx).2 i hi) y eq⟩
    have step := relative _ _ _ past (A.rate t tn)
    have eq : first P (t+1) = first P t ∩ P t := by
      ext x
      simp only [first,mem_inter,mem_filter,mem_univ,true_and,Nat.forall_lt_succ_right]
    unfold bound
    rw [eq,pow_succ,mul_comm (4^t),← mul_assoc]
    rw [one_mul] at step
    exact (Nat.mul_le_mul_right _ step).trans (ih (by omega))

set_option exponentiation.threshold 8192 in
set_option maxRecDepth 8192 in
/--
id: F4073
from: [I0607, F4065, F4071, F4072]
keywords: [short budget, verifier completion, accepted packet, work gates]

If a successful short path has to account for 1100 distinct two-bit
gates, it needs many prior passes or at least 77 fresh ones. A pass
used at two locations is not sufficient for the counting premise.
-/
theorem scarce {K : Type*} [Fintype K] [DecidableEq K] {R : ℕ → Finset Ω}
    {later : ℕ → Ω → K} (A : Attempts P view 2048) (B : Attempts R later 77)
    (s : Finset Ω) (cover : ∀ x ∈ s, ∃ t, 1100 ≤ passes P 2048 x + t ∧
      ∀ i < t, x ∈ R i) : bound (2^153) 1 s := by
  let a := univ.filter fun x => 1024 ≤ passes P 2048 x
  have ha : bound (2^154) 1 a := LaneBudget.reprice (q:=2^1024*4^2048) (d:=5^2048) a (by decide)
    (many A 1024) (by decide)
  have hb : bound (2^154) 1 (first R 77) := by
    have eq : (4:ℕ)^77 = 2^154 := by decide
    rw [← eq]
    exact uninterrupted B 77 le_rfl
  have sub : s ⊆ a ∪ first R 77 := by
    intro x hx
    obtain ⟨t,le,ok⟩ := cover x hx
    by_cases h : 1024 ≤ passes P 2048 x
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,h⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,fun i hi => ok i (by omega)⟩)
  have h := (Nat.mul_le_mul_right (2^154) ((card_le_card sub).trans (card_union_le _ _)))
  rw [add_mul] at h
  have sum := h.trans (Nat.add_le_add ha hb)
  rw [show (154:ℕ) = 153 + 1 by rfl, pow_succ, ← mul_assoc] at sum
  unfold bound
  exact Nat.le_of_mul_le_mul_right (by simpa only [mul_two] using sum) (by decide : 0 < 2)

end
end Akita.WorkPasses
