import Akita.LongReply
import Akita.SharedBins

/-! Sufficient conditions for integer-exact sliced contractions. Arithmetic
bounds do not specify the internal rounding behavior of an opaque GEMM. -/
namespace Akita.TraceProduct
open Finset

variable {I : Type*}

/--
id: F0521
from: [I0129, F0479]
keywords: [digit matrix product, inference trace, row norm]

One row norm protects any subset of the terms for any signed digit of the given magnitude.
-/
theorem partialSum (a t : Finset I) (sub : t ⊆ a) (w x : I → ℤ)
    (h : ℤ) (short : ∀ i ∈ a, |x i| ≤ h) :
    |∑ i ∈ t, w i * x i| ≤ (∑ i ∈ a, |w i|) * h := by
  rw [sum_mul]
  exact ExactAttention.scoreCap a t sub w x (fun _ => h) short

/--
id: F0522
from: [I0129, F0521]
keywords: [digit matrix product, inference trace, exact accumulation]

An accumulator that is exact for all integers through 2^24 preserves every such partial sum.
-/
theorem exactSlice (a t : Finset I) (sub : t ⊆ a) (w d : I → ℤ)
    (h : ℤ) (short : ∀ i ∈ a, |d i| ≤ h)
    (safe : (∑ i ∈ a, |w i|) * h ≤ 2^24)
    (round : ℤ → ℤ) (keeps : ∀ q, |q| ≤ 2^24 → round q = q) :
    round (∑ i ∈ t, w i * d i) = ∑ i ∈ t, w i * d i :=
  keeps _ ((partialSum a t sub w d h short).trans safe)

/--
id: F0523
from: [I0129, F0159]
keywords: [digit matrix product, inference trace, tile bound]

Combining three registered tiles still bounds the row norm by 3,072 times 2,048.
-/
theorem weight (a : Finset I) (n : a.card ≤ 3072)
    (w : I → ℤ) (short : ∀ i ∈ a, |w i| ≤ 2048) :
    (∑ i ∈ a, |w i|) ≤ 6291456 := by
  calc
    _ ≤ ∑ _ ∈ a, (2048:ℤ) := sum_le_sum short
    _ = (a.card:ℤ)*2048 := by simp
    _ ≤ 6291456 := by omega

/--
id: F0524
from: [I0129, F0523]
keywords: [digit matrix product, inference trace, radix bound]

The widest product permits at least radix four. An unsplit host reference has a 52-bit bound.
-/
theorem caps (m : ℤ) (h : m ≤ 6291456) :
    m*2 ≤ 2^24 ∧ m*2^29 < 2^52 := by omega

def next (x h : ℤ) := (x+h)/(2*h)
def low (x h : ℤ) := x - 2*h*next x h

/--
id: F0525
from: [I0129]
keywords: [digit matrix product, inference trace, balanced low limb]

The biased quotient produces a balanced low limb and an exact decomposition for either sign.
-/
theorem centered (x h : ℤ) (pos : 2 ≤ h) :
    -h ≤ low x h ∧ low x h < h ∧ x = low x h + 2*h*next x h := by
  have a := Int.emod_nonneg (x+h) (by omega : 2*h ≠ 0)
  have b := Int.emod_lt_of_pos (x+h) (by omega : 0 < 2*h)
  have c := Int.emod_add_mul_ediv (x+h) (2*h)
  unfold low next
  omega

/--
id: F0526
from: [I0129, F0525]
keywords: [digit matrix product, inference trace, peak magnitude]

The nonnegative peak follows the same biased quotient and dominates both tails.
-/
theorem nextBound (x m h : ℤ) (pos : 2 ≤ h) (cap : |x| ≤ m) :
    |next x h| ≤ next m h := by
  rcases abs_le.mp cap with ⟨a,b⟩
  have p : 0 < 2*h := by omega
  unfold next
  apply abs_le.mpr
  constructor
  · have r := Int.emod_add_mul_ediv (x+h) (2*h)
    have s := Int.emod_add_mul_ediv (m+h) (2*h)
    by_contra! neg
    have v : 2*h * ((x+h)/(2*h) + (m+h)/(2*h)) ≤ 2*h * (-1) :=
      mul_le_mul_of_nonneg_left (by omega) p.le
    have rx := Int.emod_lt_of_pos (x+h) p
    have rm := Int.emod_lt_of_pos (m+h) p
    rw [mul_add] at v
    omega
  · exact Int.ediv_le_ediv p (by omega)

/--
id: F0527
from: [I0129, F0526]
keywords: [digit matrix product, inference trace, activation termination]

The activation split strictly decreases until the terminal digit fits.
-/
theorem termination (m h : ℤ) (pos : 2 ≤ h) (more : h < m) :
    next m h < m := by
  apply (Int.ediv_lt_iff_lt_mul (by omega : 0 < 2*h)).mpr
  nlinarith

/--
id: F0528
from: [I0129, F0525]
keywords: [digit matrix product, inference trace, dot product reconstruction]

A single high-to-low multiply-add reconstructs a dot after separating a limb.
-/
theorem step (a : Finset I) (w x : I → ℤ) (h : ℤ) :
    ∑ i ∈ a, w i * x i =
      (∑ i ∈ a, w i * low (x i) h) + 2*h*(∑ i ∈ a, w i * next (x i) h) := by
  rw [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by unfold low; ring

/--
id: F0529
from: [I0129, F0528]
keywords: [digit matrix product, inference trace, stacked slices]

Stacking digit rows in one product gives the same unrounded contraction after integer recombination.
-/
theorem slices {J : Type*} (a : Finset I) (s : Finset J)
    (w x : I → ℤ) (d : J → I → ℤ) (m : J → ℤ)
    (enc : ∀ i ∈ a, x i = ∑ j ∈ s, m j * d j i) :
    ∑ i ∈ a, w i * x i = ∑ j ∈ s, m j * (∑ i ∈ a, w i * d j i) := by
  conv_rhs =>
    simp only [mul_sum]
    rw [sum_comm]
  refine sum_congr rfl fun i hi => ?_
  rw [enc i hi, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0530
from: [I0129, F0529]
keywords: [digit matrix product, inference trace, premature rounding]

Rounding partial products can change the sum even at a two-tile boundary.
-/
theorem roundOnce :
    ∃ a b : ℤ, (a+b+512)/1024 ≠ (a+512)/1024 + (b+512)/1024 := by
  exact ⟨256,256,by decide⟩

/--
id: F0531
from: [I0129, F0397]
keywords: [digit matrix product, inference trace, low octal bits]

The rounding bias preserves low octal digits and complements the top bit, including at negative sums.
-/
theorem sourceBits (x : ℤ) :
    (x+512)%512=x%512 ∧ (x+32768)%32768=x%32768 ∧
    (x+512)/512%2=1-x/512%2 ∧ (x+32768)/32768%2=1-x/32768%2 := by omega

/--
id: F0532
from: [I0129, F0531]
keywords: [digit matrix product, inference trace, gate residue]

A local activation representative and six low bits of up suffice for the Q4 gate residue.
-/
theorem gateResidue (act localCode u : ℤ) (same : 16 ∣ act-localCode) :
    (act*u+8)%16 = (localCode*(u%64)+8)%16 := by
  obtain ⟨q,h⟩ := same
  have eq : act = localCode+16*q := by omega
  have eu : u = u%64+64*(u/64) := by omega
  have z : act*u+8 = localCode*(u%64)+8 + 16*(q*u+4*localCode*(u/64)) := by
    rw [eq]
    have t := congrArg (fun y => localCode*y) eu
    dsimp only at t
    calc
      _ = localCode*u+16*q*u+8 := by ring
      _ = _ := by rw [t]; ring
  rw [z, Int.add_mul_emod_self_left]

/--
id: F0533
from: [I0129, F0504, F0524]
keywords: [digit matrix product, inference trace, contraction counts]

Raw outputs and contraction counts for the fixed prefix include all 384 tail entries.
-/
theorem bounds :
    (28*12*1024*1024 + 151936*1001:ℕ) = 504409472 ∧
    (28*15*1024*1024*1024+151936*1001*1024:ℕ) = 606709612544 ∧
    (2^24:ℤ)*2^31 < 2^63 := by decide

end Akita.TraceProduct
