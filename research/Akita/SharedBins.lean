import Akita.LowProjection
import Akita.Alphabet
import Akita.RoundTie

/-! Split equality weights inside a reflected four-digit histogram, using
the same suffix axes as the gate tables. Delay modular addition only for
the independent, unreflected column projection. -/
namespace Akita.SharedBins
open Finset
variable {A B D I K : Type*} [Field A]

/--
id: F0510
from: [I0128, F0504]
keywords: [shared histogram, sumcheck, gate lanes]

The same sixteen low axes index a gate lane and a block of 256 low planes.
-/
theorem axes (index : ℕ) (h : index < 2^22) :
    index / 256 = (index / 65536) * 256 + index % 65536 / 256 ∧
    index % 256 = index % 65536 % 256 ∧
    index / 65536 < 64 ∧ index % 65536 < 2^16 := by omega

/--
id: F0511
from: [I0128, F0510]
keywords: [shared histogram, sumcheck, equality polynomial]

Both cuts of the equality product give the same scalar at the same word.
-/
theorem regroup (u v w : A) : (w * v) * u = w * (u * v) := by ring

/--
id: F0512
from: [I0128, F0511]
keywords: [shared histogram, sumcheck, class weight]

One multiplication per block and class suffices, even for an empty class.
-/
theorem localMass (b : Finset B) (s : Finset I) (hi : B → A) (lo : I → A)
    (keep : B → I → Prop) [∀ j, DecidablePred (keep j)] :
    (∑ j ∈ b, ∑ i ∈ s with keep j i, hi j * lo i) =
    ∑ j ∈ b, hi j * (∑ i ∈ s with keep j i, lo i) := by
  simp only [mul_sum]

/--
id: F0513
from: [I0128, F0206, F0512]
keywords: [shared histogram, sumcheck, octal reflection]

Reflected octal words retain the exact range value for every challenge after block aggregation.
-/
theorem reflected [Fintype I] [Fintype K] [DecidableEq K]
    (b : Finset B) (hi : B → A) (lo : I → A)
    (key : B → I → K) (x : B → I → A) (rep : K → A)
    (ok : ∀ j i, x j i = rep (key j i) ∨ x j i = -rep (key j i) - 1) :
    (∑ j ∈ b, ∑ i, hi j * lo i * Octal.test (x j i)) =
    ∑ k, (∑ j ∈ b, hi j * (∑ i with key j i = k, lo i)) * Octal.test (rep k) := by
  conv_rhs =>
    simp only [sum_mul]
    rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  simpa only [mul_sum] using
    WordFold.histogram (key j) (fun i => hi j * lo i) (x j) rep (ok j)

/--
id: F0514
from: [I0128, F0513]
keywords: [shared histogram, sumcheck, linear combination]

Shared high weights commute with a fixed outer linear combination of slabs.
-/
theorem combine (b : Finset B) (d : Finset D) (tag : D → A) (hi : B → A)
    (mass : D → B → A) :
    (∑ i ∈ d, tag i * (∑ j ∈ b, hi j * mass i j)) =
    ∑ j ∈ b, hi j * (∑ i ∈ d, tag i * mass i j) := by
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0515
from: [I0128, F0514]
keywords: [shared histogram, sumcheck, tag counterexample]

An untagged sum alone cannot answer a different combination of the same bins.
-/
theorem laterTag :
    ∃ x y z w : ℚ, x+y=z+w ∧ x+2*y ≠ z+2*w := by
  exact ⟨0,1,1,0,by norm_num⟩

/--
id: F0516
from: [I0128, F0237]
keywords: [shared histogram, sumcheck, quintary sign]

The quintary class alone reverses the sign of a reflected contribution.
-/
theorem signedClass (a : A) :
    (-1 : A)^2 * a = a ∧ (-1 : A)^4 * a = a ∧
    (-1 : A)^5 * a = -a ∧ (-1 : A)^8 * a = a := by
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

/--
id: F0517
from: [I0128]
keywords: [shared histogram, sumcheck, accumulator bound]

Canonical coordinates of up to 65,536 inputs fit an unsigned 80-bit accumulator.
-/
theorem massLimit (s : Finset I) (v : I → ℕ) (cap : s.card ≤ 65536)
    (small : ∀ i ∈ s, v i < 2^64) :
    (∑ i ∈ s, v i) < 2^80 := by
  calc
    _ ≤ ∑ _ ∈ s, ((2:ℕ)^64-1) :=
      sum_le_sum (fun i h => by have := small i h; omega)
    _ = s.card * ((2:ℕ)^64-1) := by simp
    _ < 2^80 := by omega

def shrink (x : ℕ) := x % 2^64 + 59 * (x / 2^64)
def reduce (x : ℕ) := if shrink x < RoundTie.P then shrink x else shrink x - RoundTie.P

/--
id: F0518
from: [I0128, F0517]
keywords: [shared histogram, sumcheck, modular reduction]

One high-word correction by 59 and at most one subtraction give the canonical residue.
-/
theorem lateReduction (n : ℕ) (cap : n < 2^80) :
    shrink n < 2*RoundTie.P ∧ reduce n = n % RoundTie.P := by
  have eq : n = shrink n + RoundTie.P * (n/2^64) := by
    unfold shrink RoundTie.P
    omega
  have bound : shrink n < 2*RoundTie.P := by unfold shrink RoundTie.P; omega
  have residue : n % RoundTie.P = shrink n % RoundTie.P := by
    calc
      _ = (shrink n + RoundTie.P * (n/2^64)) % RoundTie.P :=
        congrArg (fun x => x % RoundTie.P) eq
      _ = _ := Nat.add_mul_mod_self_left _ _ _
  refine ⟨bound, ?_⟩
  rw [residue]
  unfold reduce
  split
  · exact (Nat.mod_eq_of_lt ‹_›).symm
  · rw [Nat.mod_eq_sub_mod (by omega : RoundTie.P ≤ shrink n)]
    exact (Nat.mod_eq_of_lt (by omega)).symm

/--
id: F0519
from: [I0128, F0518]
keywords: [shared histogram, sumcheck, field equality]

Deferred reduction of a single coordinate is the original field sum.
-/
theorem canonical (s : Finset I) (v : I → ℕ) (cap : s.card ≤ 65536)
    (small : ∀ i ∈ s, v i < 2^64) :
    ((reduce (∑ i ∈ s, v i) : ℕ) : ZMod RoundTie.P) =
      ∑ i ∈ s, (v i : ZMod RoundTie.P) := by
  rw [(lateReduction _ (massLimit s v cap small)).2, ZMod.natCast_mod, Nat.cast_sum]

/--
id: F0520
from: [I0128, F0504, F0512]
keywords: [shared histogram, sumcheck, operation count]

Count the shared weights, per-worker histogram, repeated products and scanned words separately.
-/
theorem costs :
    2^16 * 16 = (1048576:ℕ) ∧ 2^11 * 16 = (32768:ℕ) ∧
    156*2^22 = (654311424:ℕ) ∧ 156*64*2048 = (20447232:ℕ) ∧
    156*64*2048*32 = (156*2^22:ℕ) ∧
    156*2^14*1024 = (2617245696:ℕ) ∧
    38*9*21*2^16 = (470679552:ℕ) := by decide

end Akita.SharedBins
