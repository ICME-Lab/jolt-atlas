import Akita.WalshDistance

/-! I0718. Pick one Walsh row for a whole batch of real integer vectors. -/
namespace Akita.WalshChoose
open Finset WalshDistance VisibleComponent
noncomputable section
variable {U : Type} {n : ℕ}

/--
id: F5418
from: [I0317, I0718, F2253, E05135]
keywords: [Walsh character, integer sign, unit magnitude]

All entries of the chosen row are integer units.
-/
theorem unit (a i : Cube n) : |sign a i|=1 := by
  unfold sign
  rw [abs_prod]
  apply prod_eq_one
  intro k _
  split <;> norm_num

abbrev Batch (U : Type) (n : ℕ) := U → Cube n → ℤ
def side (x : Batch U (n+1)) (b : Bool) : Batch U n :=
  fun u => if b then part (x u) false - part (x u) true
    else part (x u) false + part (x u) true

/--
id: F5419
from: [I0317, I0718, F2254, E05134, E05150]
keywords: [Walsh fold, restricted character, sum and difference, response preservation]

A common first sign restricts every response to the smaller batch.
-/
theorem restrict (x : Batch U (n+1)) (b : Bool) (a : Cube n) (u : U) :
    H (x u) (head n (b,a))=H (side x b u) a := by
  change part (H (x u)) b a=_
  cases b
  · rw [(halves _).1]
    simp [side,H,code,mul_add,sum_add_distrib]
  · rw [(halves _).2]
    simp [side,H,code,mul_sub,sum_sub_distrib]

variable [Fintype U]
def mass (x : Batch U n) := ∑ u, ∑ i, x u i^2
def value (x : Batch U n) (a : Cube n) := ∑ u, H (x u) a^2

/--
id: F5420
from: [I0317, I0658, I0718, F2255, E05134, E05136, E05150]
keywords: [Parseval, conditional mean, simultaneous balancing, Walsh signs]

The average total response energy of all remaining choices is
the mass of the current batch, including after a partial choice.
-/
theorem mean (x : Batch U n) : (∑ a, value x a)=2^n*mass x := by
  unfold value mass
  rw [sum_comm,mul_sum]
  exact sum_congr rfl fun u _ => WalshDistance.energy (x u)

/--
id: F5421
from: [I0317, I0718, F5419, F5420, E05150]
keywords: [conditional expectations, paired signs, half energy]

The two smaller masses sum to twice the old mass.
-/
theorem halvesSum (x : Batch U (n+1)) :
    mass (side x false)+mass (side x true)=2*mass x := by
  have h := mean x
  rw [← (head n).sum_comp (value x),Fintype.sum_prod_type,Fintype.sum_bool,add_comm] at h
  have same (b : Bool) (a : Cube n) : value x (head n (b,a))=value (side x b) a := by
    simp only [value,restrict]
  simp only [same,mean,pow_succ,← mul_add,mul_assoc] at h
  exact mul_left_cancel₀ (show (2:ℤ)^n≠0 by positivity) h

def nextBit (x : Batch U (n+1)) : Bool := decide (mass x < mass (side x false))
def pick : (l : ℕ) → Batch U l → Cube l
  | 0,_ => fun _ => false
  | l+1,x => head l (nextBit x,pick l (side x (nextBit x)))

/--
id: F5422
from: [I0718, F5421, E05134, E05150]
keywords: [greedy sign, deterministic choice, nonincreasing energy]

One comparison with the old mass selects a half of no larger mass.
-/
theorem shrink (x : Batch U (n+1)) : mass (side x (nextBit x))≤mass x := by
  have := halvesSum x
  unfold nextBit
  by_cases e : mass x < mass (side x false)
  · rw [decide_eq_true e]
    omega
  · rw [decide_eq_false e]
    omega

/--
id: F5423
from: [I0718, F5419, F5422, E05134, E05150]
keywords: [linear work, Walsh selector, deterministic balance, simultaneous responses]

This recursive selection has one shared bit per level and
certifies the sum of squares of all final answers.
-/
theorem selected (x : Batch U n) : value x (pick n x)≤mass x := by
  induction n with
  | zero => simp [value,mass,H,code,sign]
  | succ n ih =>
    have h := (ih (side x (nextBit x))).trans (shrink x)
    rw [pick]
    simpa only [value,restrict] using h

end
end Akita.WalshChoose
