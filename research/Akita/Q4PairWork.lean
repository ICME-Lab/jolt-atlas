import Akita.Q4Target

/-! I0803. Conditional adaptive work calculation, distinct from the
fixed-lead product. No frozen packet is assumed to supply the needed
online owners or reference candidates. -/
namespace Akita.Q4PairWork
open Q4Guarded Suffix Finset
noncomputable section

def reserve : ℕ := 16384
def fee (w k : ℕ) := 26912*(w+reserve)^2+k*w*denom
def fits (s k : ℕ) :=
  fee 1 k*2^s≤denom*denom ∧ fee (2^s) k*2^s≤denom*denom*2^s

/--
id: F6420
from: [I0803, O0418, O0419, F6370, E05679]
keywords: [final verification, logical budget, paired verification, outer hashes]

Even counting each observed native squeeze separately, the
two explicit schedules fit this logical completion reserve.
This accounting does not include registration or extractor time.
-/
theorem logical :
    2*(1026+5906+844)=15552 ∧ 2*(1026+5913+844)=15566 ∧ 15566≤reserve := by
  decide

/--
id: F6421
from: [I0803, F4084, F6415, F6420]
keywords: [two-owner charge, headroom, 120 bits, 100 bits, all budgets]

Under the quadratic envelope the two common-rate ceilings are
150 and 268435455. The same envelope does not certify 121 bits
even with no common term.
-/
theorem ceilings :
    fits 120 150 ∧ ¬fits 120 151 ∧ fits 100 268435455 ∧
      ¬fits 100 268435456 ∧ ¬fits 121 0 := by
  unfold fits
  decide

/--
id: F6422
from: [I0803, F4084, F6421]
keywords: [nonlinear work, upper endpoints, verifier reserve, sufficient linear comparison]

Positive intermediate budgets are covered by the two endpoints,
even with the constant verifier allowance. Each unordered pair of
distinct attempts is charged once.
-/
theorem uniform {w k s : ℕ} (a : 1≤w) (b : w≤2^s) (f : fits s k) :
    (k*w*denom+(w+reserve).choose 2*(232*232))*2^s ≤ denom*denom*w := by
  have poly (x : ℕ) :
      fee x k*2^s=(26912*2^s)*x*x+
        ((2*26912*reserve+k*denom)*2^s)*x+(26912*reserve^2*2^s) := by
    unfold fee
    ring
  have low := f.1
  have high := f.2
  simp only [poly,mul_one] at low
  rw [poly] at high
  have t := WorkLevel.endpoints (26912*2^s) ((2*26912*reserve+k*denom)*2^s)
    (26912*reserve^2*2^s) _ _ low high a b
  rw [← poly] at t
  refine (Nat.mul_le_mul_right _ ?_).trans t
  rw [fee,Nat.choose_two_right,add_comm]
  apply Nat.add_le_add_right
  generalize w+reserve=y
  have h := Nat.mul_le_mul_left y (Nat.sub_le y 1)
  rw [pow_two]
  omega

variable {Ω H : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype H] [DecidableEq H]
variable {k w s : ℕ}

/--
id: F6423
from: [I0803, F4037, F4038, F4039, F4065, F6422]
keywords: [time-success ratio, classical attempts, interleaving, two distinct owners]

A chronological event per attempt with a uniform rate, two
distinct hits on the bad event outside common failures, and the
given common price suffice. The conclusion includes W above
the tested interval by the trivial probability bound.
-/
theorem adaptive (E : ℕ → Finset Ω) (view : ℕ → Ω → H) (bad common : Finset Ω)
    (hw : 1≤w) (f : fits s k)
    (past : ∀ i j, i<j → j<w+reserve → ∀ x ∈ E i, ∀ y, view j y=view j x → y ∈ E i)
    (rate : ∀ j<w+reserve, ∀ h, ((E j).filter fun x => view j x=h).card*denom ≤
      232*(univ.filter fun x => view j x=h).card)
    (other : bound denom (k*w) common)
    (both : ∀ x ∈ bad, x ∉ common → ∃ i<w+reserve, ∃ j<w+reserve,
      i≠j ∧ x ∈ E i ∧ x ∈ E j) :
    bound (2^s) w bad := by
  by_cases h : w≤2^s
  · have one (i) (a : i<w+reserve) : bound denom 232 (E i) := by
      have d := TwoOwners.relative univ (E i) (view i) (by simp) (rate i a)
      simpa only [univ_inter,card_univ] using d
    have c : bound (denom*denom) (k*w*denom) common :=
      LaneBudget.reprice common (by decide : 0<denom) other (le_of_eq (by ring))
    have u := TwoOwners.both E bad common _ one
      (fun i j u v => TwoOwners.relative _ _ _ (past i j u v) (rate j v)) c both
    exact LaneBudget.reprice bad (by decide : 0<denom*denom) u
      (by rw [mul_comm w];exact uniform hw h f)
  exact (Nat.mul_le_mul (card_le_univ bad) (le_of_not_ge h)).trans (le_of_eq (mul_comm _ _))

/--
id: F6424
from: [I0803, F4038, F6420, F6423]
keywords: [only two-hit term, fixed budget, 2^64, residual exponent]

At one budget the two-hit term alone fits 113 residual bits.
Common failures would be added before assessing the whole curve.
-/
theorem residual :
    let n := 2^64+reserve
    n.choose 2*(232*232)*2^113 ≤ denom*denom ∧
    denom*denom < n.choose 2*(232*232)*2^114 := by
  dsimp only
  rw [Nat.choose_two_right]
  decide

end
end Akita.Q4PairWork
