import Akita.CandidateChoice

/-! I0606. Conditional per-owner arithmetic. These statements refer
to a fresh random response, not to a particular implementation of
a duplex or to an independently verified native extractor. -/
namespace Akita.LaneBudget
open Finset Suffix TwoOwners
noncomputable section

section Local
variable {W X A : Type*} [Fintype X] [DecidableEq X] {q d : ℕ}

/--
id: F4063
from: [I0606]
keywords: [thinning, rejected decoding, point mass, challenge]

An exceptional bad set of decoded labels is paid only on successful
decodes. The rejection fiber needs no bound, so no statistical distance
allowance for exhaustion is required in this one-sided calculation.
-/
theorem thin [DecidableEq A] (decode : X → Option A) (labels : Finset A)
    (small : labels.card ≤ d)
    (atom : ∀ a, (univ.filter fun x => decode x = some a).card * q ≤ Fintype.card X)
    (s : Finset X) (covered : ∀ x ∈ s, ∃ a ∈ labels, decode x = some a) :
    bound q d s := by
  let part := fun a => univ.filter (fun x => decode x = some a)
  have sub : s ⊆ labels.biUnion part := by
    intro x hx
    obtain ⟨a,ha,h⟩ := covered x hx
    exact mem_biUnion.mpr ⟨a,ha,mem_filter.mpr ⟨mem_univ _,h⟩⟩
  unfold bound
  refine (Nat.mul_le_mul_right q ((card_le_card sub).trans card_biUnion_le)).trans ?_
  rw [sum_mul]
  exact (sum_le_sum (s:=labels) fun a _ => atom a).trans
    (by simpa using Nat.mul_le_mul_right (Fintype.card X) small)

/--
id: F4064
from: [I0606]
keywords: [joint work, work nonce, conditional challenge, fiber]

For one attempt, each successful work word leaves a bounded challenge
fiber. Failed work and the conditional sampler cannot be re-used as
two separate reductions of the same challenge price.
-/
theorem joint [Fintype W] [DecidableEq W] (g : ℕ) (accepted : Finset W) (s : Finset (W × X))
    (work : bound (2^g) 1 accepted)
    (stop : ∀ x ∈ s, x.1 ∈ accepted)
    (fiber : ∀ w ∈ accepted, bound q d (sectionAt s w)) :
    bound (q * 2^g) d s := by
  have eq : s.card = ∑ w ∈ accepted, (sectionAt s w).card := by
    have e : s.card = ∑ w, (sectionAt s w).card := by
      have h := Fintype.sum_prod_type (fun t : W × X => if t ∈ s then (1:ℕ) else 0)
      simpa [sectionAt, ← sum_filter] using h
    rw [e]
    symm
    refine sum_subset (subset_univ _) fun w _ hw => ?_
    exact card_eq_zero.mpr (eq_empty_of_forall_notMem fun x hx =>
      hw (stop (w,x) (mem_filter.mp hx).2))
  unfold bound at *
  rw [one_mul] at work
  rw [eq,← mul_assoc,sum_mul]
  calc
    _ ≤ (∑ _w ∈ accepted, d * Fintype.card X) * 2^g :=
      Nat.mul_le_mul_right _ (sum_le_sum fiber)
    _ = (accepted.card * 2^g) * (d * Fintype.card X) := by simp; ring
    _ ≤ _ := (Nat.mul_le_mul_right _ work).trans (le_of_eq (by rw [Fintype.card_prod];ring))

omit [DecidableEq X] in
/--
id: F4065
from: [I0606]
keywords: [local grinding, integer price, finite domain, rate]

Transfer one exact conditional rate to another denominator.
-/
theorem reprice {r e : ℕ} (s : Finset X) (pos : 0 < q)
    (paid : bound q d s) (price : d * r ≤ e * q) :
    bound r e s := by
  unfold bound at *
  apply Nat.le_of_mul_le_mul_right _ pos
  calc
    _ = (s.card*q) * r := by ring
    _ ≤ _ := (Nat.mul_le_mul_right _ paid).trans (by
      rw [mul_right_comm d, mul_right_comm e]
      exact Nat.mul_le_mul_right _ price)

/--
id: F4066
from: [I0606, F4063, F4064, F4065]
keywords: [joint work and challenge, rejection, typed address, conditional rate]

A work-constrained address with random decoding can use the local
price when the bad-set premise already includes all obligations
charged to it. Every attempted work word must belong to the horizon.
-/
theorem priced [Fintype W] [DecidableEq W] [DecidableEq A] (g : ℕ)
    (accepted : Finset W) (s : Finset (W × X)) (decode : W → X → Option A)
    (labels : W → Finset A) (pos : 0 < q)
    (work : bound (2^g) 1 accepted)
    (small : ∀ w ∈ accepted, (labels w).card ≤ d)
    (atom : ∀ w ∈ accepted, ∀ a, (univ.filter fun x => decode w x = some a).card * q ≤
      Fintype.card X)
    (pass : ∀ x ∈ s, x.1 ∈ accepted)
    (bad : ∀ x ∈ s, ∃ a ∈ labels x.1, decode x.1 x.2 = some a)
    (price : d * 2^128 ≤ q * 2^g) : bound (2^128) 1 s := by
  have k : bound (q * 2^g) d s := by
    apply joint g accepted s work pass
    intro w hw
    exact thin (decode w) (labels w) (small w hw) (atom w hw) _ fun x hx =>
      bad (w,x) (mem_filter.mp hx).2
  exact reprice s (Nat.mul_pos pos (by positivity)) k (by simpa only [one_mul] using price)

end Local

def debit (units : ℕ) :=
  units * horizon^2 + horizon * (horizon-1) / 2 * (10*10)

/--
id: F4067
from: [I0599, I0606]
keywords: [headroom, conditional soundness, 120 bits, 100 bits, query budget]

Exact maximum whole multiples of the squared horizon for the
remaining terms at each target. This is a budget, not a bound on
the actual terms.
-/
theorem limits :
    debit 13 * 2^122 ≤ fieldSize^2 ∧ fieldSize^2 < debit 14 * 2^122 ∧
    debit 77 * 2^121 ≤ fieldSize^2 ∧ fieldSize^2 < debit 78 * 2^121 ∧
    debit 205 * 2^120 ≤ fieldSize^2 ∧ fieldSize^2 < debit 206 * 2^120 ∧
    debit 268435405 * 2^100 ≤ fieldSize^2 ∧ fieldSize^2 < debit 268435406 * 2^100 := by
  decide

section Threshold
variable {Ω : Type*} [Fintype Ω]

/--
id: F4068
from: [I0606, F4065, F4067]
keywords: [sufficient bound, paired application, target bits, remaining loss]

Expose the common-error allowance as a hypothesis of each target,
without a fixed arbitrary value for the common price.
-/
theorem levels (s : Finset Ω) :
    (bound (fieldSize*fieldSize) (debit 205) s → bound (2^120) 1 s) ∧
    (bound (fieldSize*fieldSize) (debit 268435405) s → bound (2^100) 1 s) := by
  have pos : 0 < fieldSize*fieldSize := by decide
  constructor
  · intro h
    exact reprice s pos h (by simpa only [one_mul,pow_two] using limits.2.2.2.2.1)
  · intro h
    exact reprice s pos h (by simpa only [one_mul,pow_two] using limits.2.2.2.2.2.2.1)

end Threshold
end
end Akita.LaneBudget
