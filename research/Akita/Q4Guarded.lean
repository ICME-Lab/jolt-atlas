import Akita.Q4Credit

/-! I0803. Two different guard costs, one common denominator.
The work word and the subsequent decoded draws are fresh ideal
coordinates at the first query of this logical address. -/
namespace Akita.Q4Guarded
open Q4Field Q4Words Q4Histogram Finset Suffix
open scoped Q4Field
noncomputable section

abbrev Work := Fin (2^64)
def maskSet (n g : ℕ) := univ.filter fun a : Fin (2^n) => a.val%2^g=0
abbrev pass := maskSet 64
def denom := ShiftWork.order

/--
id: F6411
from: [I0803, F4064, O0418]
keywords: [work guard, low bits, 64-bit word, conditional rate]

For a fresh 64-bit word the low g zero bits contribute at most
one successful choice in 2^g, including both application guards.
-/
theorem mask {n g : ℕ} (h : g≤n) : bound (2^g) 1 (maskSet n g) := by
  have z : 2^(n-g)*2^g=(2:ℕ)^n := by rw [← pow_add,Nat.sub_add_cancel h]
  have t : (maskSet n g).card ≤ (range (2^(n-g))).card := by
    apply card_le_card_of_injOn (fun i : Fin (2^n) => i.val/2^g)
    · intro i _
      exact mem_range.mpr ((Nat.div_lt_iff_lt_mul (by positivity)).mpr (by rw [z];exact i.isLt))
    intro i a j b eq
    have f (x : Fin (2^n)) (hx : x ∈ maskSet n g) : x.val/2^g * 2^g=x.val := by
      have l : x.val%2^g=0 := (mem_filter.mp hx).2
      simpa only [mul_comm (2^g),l,zero_add] using Nat.mod_add_div x.val (2^g)
    exact Fin.ext ((f i a).symm.trans ((congrArg (· * 2^g) eq).trans (f j b)))
  unfold bound
  rw [card_range] at t
  rw [one_mul,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ t).trans z.le

variable {A : Type} [Fintype A] [DecidableEq A] {d g k : ℕ}

/--
id: F6412
from: [I0803, F4064, F4065, F5916, F6411]
keywords: [joint address, guarded challenge, counted once, rollback, normalization]

Convert a conditional challenge price into a price per fresh
attempt. The bad-set condition may depend on the work word.
-/
theorem rate (s : Finset (Work × A)) (h : g≤64)
    (paid : ∀ x ∈ s, x.1 ∈ pass g)
    (price : ∀ i ∈ pass g, bound (Q E) d (Suffix.sectionAt s i))
    (budget : d≤k*2^g) : bound denom k s := by
  have j := LaneBudget.joint g (pass g) s (mask h) paid price
  rw [show Q E=denom from Q4Field.size] at j
  exact LaneBudget.reprice (q:=denom*2^g) (d:=d) s (Nat.mul_pos (by decide) (by positivity)) j
    (by rw [mul_comm denom,← mul_assoc];exact Nat.mul_le_mul_right _ budget)

/--
id: F6413
from: [I0803, F5923, F6316, F6412]
keywords: [early pole, 24 bits, public counts, 128 units, both modes]

Either form of the early guard has price 128 in units of inverse
extension order. Both elements follow the same successful prefix.
-/
theorem first (z : Source) (s : Finset (Work × E × E))
    (paid : ∀ x ∈ s, x.1 ∈ pass 24)
    (bad : (¬valid z ∧ ∀ x ∈ s, passes z x.2) ∨
      (¬Q4OneDraw.exactCounts z ∧ ∀ x ∈ s, Q4OneDraw.receipt z x.2)) :
    bound denom 128 s := by
  refine rate (d:=2^31) (g:=24) (k:=128) s (by decide) paid ?_ (by decide)
  intro i _
  rcases bad with ⟨a,b⟩|⟨a,b⟩
  · exact Q4Words.risk z a _ fun x h => b (i,x) (mem_filter.mp h).2
  exact Q4OneDraw.risk z a _ fun x h => b (i,x) (mem_filter.mp h).2

/--
id: F6414
from: [I0803, F5934, F5966, F6412]
keywords: [late histogram, 22 bits, one pole, 232 units]

Fix the submitted histogram and its column label before the
work attempt. Round the price up only after the guard.
-/
theorem second (v : Input) (z : E) (h : Lines) (s : Finset (Work × E))
    (paid : ∀ x ∈ s, x.1 ∈ pass 22)
    (bad : ¬Match v z h) (ok : ∀ x ∈ s, Pole v z h x.2) :
    bound denom 232 s := by
  refine rate (d:=971571199) (g:=22) (k:=232) s (by decide) paid ?_ (by decide)
  exact fun i _ => Nat.mul_le_mul_right _ (late v z h bad _ fun x a => ok (i,x) (mem_filter.mp a).2)

/--
id: F6415
from: [I0803, F6413, F6414]
keywords: [integer bound, guarded comparison, one address, degree]

These are the smallest integer ceilings of the stated guarded
degree bounds. They do not determine the whole application rate.
-/
theorem rounding :
    2^31=128*2^24 ∧ 231*2^22<971571199 ∧ 971571199≤232*2^22 := by decide

end
end Akita.Q4Guarded
