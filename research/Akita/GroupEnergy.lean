import Akita.LowEnergy
import Akita.IntervalStride

/-! I0500. Exact signed ranges through grouped second moments. -/
namespace Akita.GroupEnergy
open Finset LowEnergy RoundTie

def cost (l : ℤ) := l*(l+1)
abbrev cap : ℤ := 1073725440
variable {I : Type*}

/--
id: F3382
from: [I0500, F0672, F3339, E03539, E03540]
keywords: [shifted square, signed digit, lower endpoint, canonical split]

The integer polynomial is nonnegative even at the two central sites.
-/
theorem sides (x : ℤ) : 0 ≤ cost x ∧
    (tight x → cost x ≤ 2^30-32768) ∧
    (¬tight x → 2^30+32768 ≤ cost x) := by
  unfold tight cost
  refine ⟨?_,?_,?_⟩
  · rcases le_total 0 x with h|h
    · exact mul_nonneg h (by omega)
    by_cases a : x=0
    · simp [a]
    exact mul_nonneg_of_nonpos_of_nonpos h (by omega)
  · rintro ⟨a,b⟩
    nlinarith [mul_nonneg (show 0 ≤ x+32768 by omega) (show 0 ≤ 32767-x by omega)]
  · intro h
    rcases (show x ≤ -32769 ∨ 32768 ≤ x by omega) with h|h
    · nlinarith [sq_nonneg (x+32769)]
    · nlinarith [sq_nonneg (x-32768)]

/--
id: F3383
from: [I0500, F1749, F3382, E03540]
keywords: [interval stride, unary histogram, energy encoding, coverage]

The same width for both digits gives an exact initial interval.
-/
theorem digits (u : ℤ) :
    (∃ b, 0 ≤ b ∧ b < 65536 ∧ 0 ≤ u-16383*b ∧ u-16383*b < 65536) ↔
    0 ≤ u ∧ u ≤ cap := by
  have h := IntervalStride.image 65536 65535 16383 u (by decide) (by decide)
  unfold IntervalStride.enc SharedDivisor.low at h
  unfold cap
  rw [← show SharedDivisor.low (65536+16383*65535) u ↔ 0 ≤ u ∧ u ≤ 1073725440
      from by unfold SharedDivisor.low; omega]
  unfold SharedDivisor.low
  rw [← h]
  constructor <;> rintro ⟨b,hb,top,e⟩ <;> exact ⟨b,hb,by omega,e⟩

/--
id: F3384
from: [I0500, F1749, F3382, F3383, E03539, E03540]
keywords: [singleton, completeness, signed low, stride]

A signed singleton always works in either format.
-/
theorem singleton (x : ℤ) :
    tight x ↔ ∃ b, 0 ≤ b ∧ b < 65536 ∧ 0 ≤ cost x-16383*b ∧ cost x-16383*b < 65536 := by
  rw [digits]
  unfold cap
  obtain ⟨a,b,c⟩ := sides x
  constructor
  · intro h
    specialize b h
    omega
  · intro h
    by_contra k
    specialize c k
    omega

/--
id: F3385
from: [I0500, F3323, F3337, F3339, F3382, E03539, E03540]
keywords: [group energy, field lift, loose filter, canonical low]

A field equality for one bounded group proves its entire integer sum.
No half-modulus absolute value bound on the sum is needed.
-/
theorem lift (s : Finset I) (x : I → ℤ) (n : s.card ≤ 1024)
    (lo : ∀ i ∈ s, |x i| ≤ 4*K) (u : ℤ) (hu : 0 ≤ u ∧ u ≤ cap)
    (eqn : ((∑ i ∈ s, cost (x i) : ℤ) : ZMod P) = (u : ZMod P)) :
    ∑ i ∈ s, cost (x i) = u := by
  have hn : (s.card:ℤ) ≤ 1024 := by omega
  have small : ∑ i ∈ s, cost (x i) < (P:ℤ) := by
    calc
      _ ≤ ∑ _i ∈ s, (4*K)*(4*K+1) := by
        refine sum_le_sum fun i hi => ?_
        have a := lo i hi
        rw [abs_le] at a
        unfold cost
        nlinarith [mul_nonneg (show 0 ≤ 4*K-x i by omega) (show 0 ≤ 4*K+x i by omega)]
      _ = s.card * ((4*K)*(4*K+1)) := by simp
      _ < (P:ℤ) := by unfold K P; omega
  have h0 : 0 ≤ ∑ i ∈ s, cost (x i) := sum_nonneg fun i _ => (sides _).1
  have e := congrArg (fun v : ZMod P => (v.val:ℤ)) eqn
  change ((ZMod.val _):ℤ) = ((ZMod.val _):ℤ) at e
  rw [ZMod.val_intCast, ZMod.val_intCast, Int.emod_eq_of_lt h0 small,
    Int.emod_eq_of_lt hu.1 (by unfold P; unfold cap at hu; omega)] at e
  exact e

/--
id: F3386
from: [I0500, F3382, F3383, F3385, E03540]
keywords: [group certificate, exact signed interval, two ordinary ranges, canonical high]

Only the sum needs two ordinary range reads.
-/
theorem recover (s : Finset I) (x : I → ℤ) (n : s.card ≤ 1024)
    (lo : ∀ i ∈ s, |x i| ≤ 4*K) (a b : ℤ)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (eqn : ((∑ i ∈ s, cost (x i) : ℤ) : ZMod P) = ((a+16383*b:ℤ) : ZMod P)) :
    ∑ i ∈ s, cost (x i) = a+16383*b ∧ ∀ i ∈ s, tight (x i) := by
  have h := (digits (a+16383*b)).mp ⟨b,hb.1,hb.2,by omega,by omega⟩
  have p := lift s x n lo _ h eqn
  refine ⟨p,fun i hi => ?_⟩
  have d : cost (x i) ≤ ∑ j ∈ s, cost (x j) :=
    single_le_sum (f:=fun j => cost (x j)) (fun _ _ => (sides _).1) hi
  by_contra bad
  have c := (sides (x i)).2.2 bad
  unfold cap at h
  omega

/--
id: F3387
from: [I0500, F3342, F3382, F3386, E03539, E03540]
keywords: [quadratic contraction, residual energy, sparse high, grouped sum]

Recover the original energy from one linear read after summing the costs.
-/
theorem restore (l h : LowEnergy.Row) :
    Residue.energy (fun i => LowEnergy.join (l i) (h i)) =
      ((∑ i, cost (l i)) - ∑ i, l i) + change l h := by
  unfold Residue.energy cost LowEnergy.join change
  rw [← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3388
from: [I0500, F0669, F3386, E03349, E03539]
keywords: [uniqueness, centered radix, canonical split, high correction]

After the group test the high integer is the prescribed one.
-/
theorem canonical (x h : ℤ) (t : tight x) :
    (LowEnergy.join x h+32768)/65536 = h := by
  unfold tight at t
  unfold LowEnergy.join
  omega

end Akita.GroupEnergy
