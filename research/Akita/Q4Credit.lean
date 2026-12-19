import Akita.Q4Attempts

/-! I0803. The slack from a cheaper class is available only on
its actual support. Count all attempted slots unconditionally. -/
namespace Akita.Q4Credit
open Finset Suffix WorkPasses WorkCurve
noncomputable section
variable {Ω J : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype J] [DecidableEq J]
variable {w d r q c n : ℕ}

def long (n : ℕ) (G : ℕ → Finset Ω) (w : ℕ) :=
  univ.filter fun x => n ≤ passes G w x

variable (E G : ℕ → Finset Ω) (v : ℕ → Ω → J)

structure Prices (q w d r : ℕ) : Prop where
  le : r ≤ d
  known : ∀ i<w, ∀ x ∈ G i, ∀ y, v i y=v i x → y ∈ G i
  rate : ∀ i<w, ∀ h,
    ((E i).filter fun x => v i x=h).card*q ≤
      (if ∃ x ∈ G i, v i x=h then r else d)*(univ.filter fun x => v i x=h).card

/--
id: F6407
from: [I0803, F4077, F4078, F6405, F6406]
keywords: [completion, adaptive credit, varying cutoff, selected attempts]

A verification expense carried by the long paths may be charged
against the total saving on all selected attempts.
-/
theorem debit (C : Finset Ω)
    (completion : C.card*q≤c*(long n G w).card) (budget : c≤(d-r)*n) :
    C.card*q≤(d-r)*(∑ i ∈ range w, (G i).card) := by
  refine (completion.trans (Nat.mul_le_mul_right _ budget)).trans ?_
  rw [mul_assoc]
  apply Nat.mul_le_mul_left
  calc
    _ = ∑ _x ∈ long n G w, n := by simp [mul_comm]
    _ ≤ ∑ x ∈ long n G w, passes G w x := sum_le_sum fun _ hx => (mem_filter.mp hx).2
    _ ≤ ∑ x, passes G w x := sum_le_sum_of_subset (subset_univ _)
    _ = _ := by unfold passes;rw [sum_comm];simp

/--
id: F6408
from: [I0803, F4074, F4078, F6407]
keywords: [work, verifier, per-attempt rate, conditional history, no conditioning]

The rate attached to each attempt must pay for the full event at
that attempt, including all obligations with a common owner.
-/
theorem account (h : Prices E G v q w d r) (C S : Finset Ω)
    (completion : C.card*q≤c*(long n G w).card) (budget : c≤(d-r)*n)
    (cover : S ⊆ (range w).biUnion E ∪ C) :
    bound q (d*w) S := by
  have z := sum_le_sum (s:=range w) fun i hi =>
    slot (E i) (G i) (v i) h.le (h.known _ (mem_range.mp hi)) (h.rate _ (mem_range.mp hi))
  rw [sum_add_distrib,← sum_mul,← mul_sum,sum_const,card_range,smul_eq_mul] at z
  unfold bound
  refine (Nat.mul_le_mul_right q ((card_le_card cover).trans (card_union_le _ _))).trans ?_
  rw [add_mul]
  exact (Nat.add_le_add (Nat.mul_le_mul_right _ card_biUnion_le)
    (debit G C completion budget)).trans (z.trans (le_of_eq (by ring)))

/--
id: F6409
from: [I0803, F4079, F4081, F6405, F6406, F6408]
keywords: [single packet, positive budgets, final verifier, short paths, additive tail]

Add the rare short event to the amortized long-path calculation.
Any failures not included in the pricing hypotheses must still
be accounted for separately.
-/
theorem single (h : Prices E G v q w d r) (C S : Finset Ω)
    (completion : C.card*q≤c*(long n G w).card) (budget : c≤(d-r)*n)
    (cover : S ∩ long n G w ⊆ (range w).biUnion E ∪ C)
    (short : bound (2^153) 1 (S \ long n G w)) :
    bound (q*2^153) (d*w*2^153+q) S := by
  have a := account E G v h C _ completion budget cover
  unfold bound at *
  rw [one_mul] at short
  calc
    _ = ((S ∩ long n G w).card*q)*2^153+((S \ long n G w).card*2^153)*q := by
      rw [← card_sdiff_add_card_inter S (long n G w)]
      ring
    _ ≤ _ := (Nat.add_le_add (Nat.mul_le_mul_right _ a)
      (Nat.mul_le_mul_right _ short)).trans (le_of_eq (by ring))

/--
id: F6410
from: [I0803, F4076, F6404, F6407, E05674]
keywords: [parameter arithmetic, 421 checks, verifier debit, rate ceiling]

With 7359 application units and 421 sites all at rate r,
the largest affordable integer r depends on the cutoff. If a
fresh-reached calculation justifies twice r, the ceiling changes.
-/
theorem ceilings :
    7359+421*91 ≤ (232-91)*324 ∧ (232-92)*324 < 7359+421*92 ∧
    7359+421*119 ≤ (232-119)*512 ∧ (232-120)*512 < 7359+421*120 ∧
    7359+2*216 ≤ (232-216)*512 ∧ (232-217)*512 < 7359+2*217 := by
  decide

end
end Akita.Q4Credit
