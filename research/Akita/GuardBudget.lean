import Akita.ShiftWork
import Akita.CutPath

/-! I0207. Compare the sum of fixed-address charges with the price of
adaptive attempts. Keep the trial count, the per-trial cap and the
extraction-time factor separate. -/
namespace Akita.GuardBudget
open Finset ShiftWork Suffix
variable {I : Type*} {B : Type*} [Fintype B]

/--
id: F1402
from: [I0207]
keywords: [conditional loss, weighted support, finite experiments]

A sum of event counts with nonnegative multiplicities obeys the corresponding sum of local loss bounds in a common finite space.
-/
theorem cumulative (s : Finset I) (w d : I → ℕ) (r : I → Finset B) (q : ℕ)
    (part : ∀ i ∈ s, bound q (d i) (r i)) :
    (∑ i ∈ s, w i * (r i).card) * q ≤ (∑ i ∈ s, w i * d i) * Fintype.card B := by
  rw [sum_mul,sum_mul]
  refine sum_le_sum fun i hi => ?_
  rw [mul_assoc, mul_assoc]
  exact Nat.mul_le_mul_left _ (part i hi)

/--
id: F1403
from: [I0207]
keywords: [adaptive queries, verifier completions, maximum loss]

Separate one possible verifier completion per site from an aggregate budget of extra queries at the largest weight.
-/
theorem supports (s : Finset I) (hits complete : I → ℕ) (weight : I → ℕ)
    (m h : ℕ) (upper : ∀ i ∈ s, weight i ≤ m)
    (budget : ∑ i ∈ s, hits i ≤ h) (once : ∀ i ∈ s, complete i ≤ 1) :
    (∑ i ∈ s, (hits i + complete i) * weight i) ≤ h * m + ∑ i ∈ s, weight i := by
  simp_rw [add_mul]
  rw [sum_add_distrib]
  refine Nat.add_le_add ?_ ?_
  · exact (sum_le_sum fun i hi => Nat.mul_le_mul_left (hits i) (upper i hi)).trans
      (by rw [← sum_mul]; exact Nat.mul_le_mul_right _ budget)
  · exact sum_le_sum fun i hi => by simpa using Nat.mul_le_mul_right (weight i) (once i hi)

/--
id: F1404
from: [I0207]
keywords: [query allocation, support function]

Without a restriction on query allocation the linear objective can spend every extra query at any chosen site.
-/
theorem concentrated (s : Finset I) (profit : I → ℕ) (i : I) (hi : i ∈ s)
    (h : ℕ) : ∃ hits : I → ℕ, (∑ j ∈ s, hits j) = h ∧
    (∑ j ∈ s, hits j * profit j) = h * profit i := by
  classical
  refine ⟨fun j => if j=i then h else 0, ?_, ?_⟩
  · simp [hi]
  · simp [ite_mul,hi]

/--
id: F1405
from: [I0207]
keywords: [work allocation, mean trials, peak loss]

If each loss divided by its work is bounded by a common peak, the summed work times the peak covers the sum of losses.
-/
theorem ordinary (s : Finset I) (w d : I → ℕ) (unit peak : ℕ)
    (price : ∀ i ∈ s, d i * unit ≤ peak * w i) :
    (∑ i ∈ s, d i) * unit ≤ peak * ∑ i ∈ s, w i := by
  rw [sum_mul,mul_sum]
  exact sum_le_sum price

/--
id: F1406
from: [I0207, F1405]
keywords: [proof of work, query budget, aggregate threshold]

When the allowed query count covers total work, meeting the scaled maximum-based bound requires the raw sum of losses to fit the budget.
-/
theorem floor (s : Finset I) (w d : I → ℕ) (unit peak h q target : ℕ)
    (price : ∀ i ∈ s, d i * unit ≤ peak * w i)
    (trials : (∑ i ∈ s, w i) ≤ h)
    (enough : (h * peak) * target ≤ q * unit) (pos : 0 < unit) :
    (∑ i ∈ s, d i) * target ≤ q := by
  apply Nat.le_of_mul_le_mul_right _ pos
  calc
    _ = (∑ i ∈ s, d i) * unit * target := by ring
    _ ≤ (peak * h) * target :=
        Nat.mul_le_mul_right _ ((ordinary s w d unit peak price).trans (Nat.mul_le_mul_left _ trials))
    _ ≤ _ := by rw [mul_comm peak]; exact enough

/--
id: F1407
from: [I0207]
keywords: [dyadic work, two comparisons]

Two inequalities on local prices imply a lower bound on their combined trial charge.
-/
theorem bestTwo (small large u v peak : ℕ)
    (first : small ≤ peak * u) (second : large ≤ peak * v) :
    small + large ≤ (u+v) * peak := by
  rw [mul_comm, mul_add]
  exact Nat.add_le_add first second

/--
id: F1408
from: [I0207]
keywords: [work imbalance, guard cost]

If either price has strict slack at the peak then the summed work times the peak strictly exceeds the raw sum of losses.
-/
theorem failure (large small u v peak : ℕ)
    (first : large ≤ peak*u) (second : small ≤ peak*v)
    (bad : peak*u > large ∨ peak*v > small) :
    large + small < (u+v) * peak := by
  rw [mul_comm, mul_add]
  omega

/--
id: F1409
from: [I0207]
keywords: [loss per query, work allocation]

At equal loss per trial, the weighted sums of the two trial counts meet the continuous lower bound by cross multiplication.
-/
theorem equalPrice (a b u v : ℕ) (aHigh : a*v ≥ b*u)
    (vSmall : a*v ≤ b*u) :
    a * (u+v) = (a+b)*u ∧ b*(u+v) = (a+b)*v := by
  have h := Nat.le_antisymm vSmall aHigh
  rw [mul_add,mul_add,add_mul,add_mul,h]
  constructor <;> ring

/--
id: F1410
from: [I0207]
keywords: [integer prices, query protection]

A least feasible number of work bits minimizes the untruncated mean trials among all integer choices satisfying the same inequality.
-/
theorem necessity (q d n g : ℕ) (ok : priced q d n g)
    (step : ∀ k, k < g → ¬ priced q d n k) (alt : ℕ) (fit : priced q d n alt) :
    2^g ≤ 2^alt ∧ priced q d n g := by
  refine ⟨Nat.pow_le_pow_right (by decide) ?_,ok⟩
  exact le_of_not_gt fun bad => step alt bad fit

/--
id: F1411
from: [I0207]
keywords: [monotonicity, field order, minimal work]

If one fewer bit fails the local field inequality then every smaller choice fails.
-/
theorem bitStep (q d n g : ℕ) (tight : ¬priced q d n (g-1)) :
    ∀ j, j < g → ¬priced q d n j := by
  intro j lt good
  apply tight
  exact good.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (by omega)))

/--
id: F1412
from: [I0207]
keywords: [dyadic guard, imbalance]

When the trial counts differ by a factor of at least two the peak times their sum covers three times the smaller loss.
-/
theorem ratio (a b u v p : ℕ) (prices : a ≤ u*p ∧ b ≤ v*p)
    (wide : 2*v ≤ u ∨ 2*u ≤ v) :
    3*min a b ≤ (u+v)*p := by
  have h := min_le_left a b
  have k := min_le_right a b
  rcases wide with l|r
  · have z := Nat.mul_le_mul_right p l
    rw [mul_assoc] at z
    rw [add_mul]
    omega
  · have z := Nat.mul_le_mul_right p r
    rw [mul_assoc] at z
    rw [add_mul]
    omega

/--
id: F1413
from: [I0207, F1412]
keywords: [optimal work, powers of two]

For two losses within a factor of three halves, any dyadic trial counts times their common peak must cover twice the larger loss.
-/
theorem balanced (a b u v p : ℕ) (le : b ≤ a) (near : 2*a ≤ 3*b)
    (prices : a ≤ 2^u*p ∧ b ≤ 2^v*p) :
    2*a ≤ (2^u+2^v)*p := by
  rcases lt_trichotomy u v with h|rfl|h
  · apply le_trans near
    have z := ratio a b (2^u) (2^v) p prices
    rw [min_eq_right le] at z
    apply z
    right
    rw [mul_comm, ← pow_succ]
    exact Nat.pow_le_pow_right (by decide) h
  · rw [add_mul]
    omega
  · apply le_trans near
    have z := ratio a b (2^u) (2^v) p prices
    rw [min_eq_right le] at z
    apply z
    left
    rw [mul_comm, ← pow_succ]
    exact Nat.pow_le_pow_right (by decide) h

/--
id: F1414
from: [I0207]
keywords: [attention, residue table, comparison budget]

The two full-size losses satisfy the balanced condition. Their sum exceeds the 100-bit budget and twice the larger loss fits only the 99-bit budget of these two thresholds.
-/
theorem realPair :
    let a := 254803968
    let b := 234946560
    let q := (2^64-59)^2
    b ≤ a ∧ 2*a ≤ 3*b ∧ (a+b)*2^100 > q ∧
    (2*a)*2^99 < q ∧ (2*a)*2^100 > q := by decide

/--
id: F1415
from: [I0207]
keywords: [split histograms, error margin]

At the halved early size the allowance for the remaining terms at 100 bits lies strictly between the stated two offsets.
-/
theorem withMargin :
    let q := (2^64-59)^2
    let d := 127401984
    let n := 117440512+65536
    n ≤ d ∧ (2*d+12582912)*2^100 < q ∧
    (2*d+13631488)*2^100 > q := by decide

/--
id: F1416
from: [I0207]
keywords: [Akita, local pricing, aggregation]

The exact field deficit affects the cost of a quadratic check. Between 282 and 283 units of 2⁻¹²⁸ fit the 119-bit envelope but exceed the 120-bit envelope.
-/
theorem oneMore :
    let p := (2^64-59)^2
    let cap := 2^128
    let d := 4095
    priced p d 128 12 ∧ ¬priced p d 128 11 ∧
    priced p 2 128 2 ∧ ¬priced p 2 128 1 ∧
    (282:ℕ)*2^120 > cap ∧ 283*2^119 < cap := by
  unfold priced
  decide

/--
id: F1417
from: [I0207, F1413]
keywords: [honest work, adaptive queries, Qwen3-0.6B]

A query allowance covering both ideal mean trial counts makes the maximum-based two-comparison ledger exceed the 100-bit target, for every choice of work bits.
-/
theorem jointBarrier (u v scale m trials : ℕ) (pos : 0 < scale)
    (prices : 254803968*scale ≤ 2^u*m ∧ 234946560*scale ≤ 2^v*m)
    (enough : 2^u+2^v ≤ trials) :
    trials*m*2^100 > (2^64-59)^2*scale := by
  have h := balanced _ _ _ _ _ (Nat.mul_le_mul_right _ (by decide : 234946560 ≤ 254803968))
    (by rw [← mul_assoc,← mul_assoc]; exact Nat.mul_le_mul_right _ (by decide)) prices
  have k := h.trans (Nat.mul_le_mul_right _ enough)
  calc
    _ < (2*254803968*2^100)*scale := Nat.mul_lt_mul_of_pos_right (by decide) pos
    _ = (2*(254803968*scale))*2^100 := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ k

/--
id: F1418
from: [I0207]
keywords: [attention, residual, late table, balanced chunks]

Halving each of the three populations yields the stated loss numbers. Twice the resulting maximum fits the 100-bit threshold but exceeds the 101-bit threshold.
-/
theorem balancedSplit :
    let t := 1024
    let per := 200*128*t + 8*t*t
    let early := 7*(per/2) + 12*1024*t/2
    let residual := 57*4*1024*t/2
    let late := 14*8*t*t+65536
    early = 127401984 ∧ residual = 119537664 ∧ late = 117506048 ∧
    2*early*2^100 < (2^64-59)^2 ∧ 2*early*2^101 > (2^64-59)^2 := by decide

end Akita.GuardBudget
