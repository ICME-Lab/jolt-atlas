import Akita.AlignedRuns
import Akita.CutForest

/-! I0731. Keep the two axes of the verifier's lookup dictionary
separate, even for the one-position shift of the predecessor. -/
namespace Akita.TerminalTiles
open Finset QuotientReads AlignedRuns
variable {F P H T C : Type*} [Field F]

/--
id: F5504
from: [I0731, F0920, F1140, F2559, F2560]
keywords: [equality weight, strict prefix, split address, lookup boundary]

A strict prefix uses two short prefix arrays and at most one local
weight. The last complete boundary needs no high address lookup.
-/
theorem splitPrefix (x y : List F) (q r : ℕ) (fit : q ≤ 2^y.length)
    (lo : r ≤ 2^x.length) :
    (∑ i ∈ range (2^x.length*q+r), weight (x++y) i) =
    pref y q + (if r=0 then 0 else weight y q * pref x r) := by
  have part (a b : ℕ) (ok : b ≤ 2^x.length) :
      (∑ i ∈ range b, weight (x++y) (2^x.length*a+i)) =
        weight y a * ∑ i ∈ range b, weight x i := by
    rw [mul_sum]
    exact sum_congr rfl fun i hi => by
      rw [PackedForest.factorWeight _ _ _ _ (lt_of_lt_of_le (mem_range.mp hi) ok), mul_comm]
  have rows (n : ℕ) :
      (∑ i ∈ range (2^x.length*n), weight (x++y) i) =
      ∑ i ∈ range n, weight y i := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.mul_succ, sum_range_add, ih, part n _ le_rfl, CutForest.mass,
        mul_one, sum_range_succ]
  rw [sum_range_add,rows,part q r lo,leftMass _ _ fit,leftMass _ _ lo]
  split
  · subst r
    simp
  · rfl

/--
id: F5505
from: [I0731, F2559, E05244]
keywords: [shifted predecessor, constant run, interval mass, last entry]

Move a run's contribution to its own interval and its successor
interval. The latter can be one shorter at the right boundary. The
initial predecessor is a separate scalar at index zero.
-/
theorem shiftedRun (x : List F) (a n k : ℕ)
    (endNow : a+n ≤ 2^x.length) (endNext : a+1+k ≤ 2^x.length)
    (z v : F) :
    (∑ i ∈ range n, z * weight x (a+i) * v) +
      (∑ i ∈ range k, weight x (a+1+i) * v) =
    v * (z * (pref x (a+n)-pref x a) + (pref x (a+1+k)-pref x (a+1))) := by
  rw [leftMass _ _ endNow, leftMass _ _ (show a ≤ 2^x.length by omega),
    leftMass _ _ endNext, leftMass _ _ (show a+1 ≤ 2^x.length by omega),
    sum_range_add, sum_range_add (f := weight x) (a+1) k, add_sub_cancel_left,
    add_sub_cancel_left, ← sum_mul, ← sum_mul, ← mul_sum]
  ring

/--
id: F5506
from: [I0731, F0512, F5499, E05244]
keywords: [segmented rank one, signed trace, plane projection, lane, head]

Contract a family of outstanding linear reads, including repeated
plane addresses. The same identity applies to the constant offset
with all three terminal masks set to one.
-/
theorem contract (ps : Finset P) (hs : Finset H) (ts : Finset T) (cs : Finset C)
    (p : P → F) (v : P → H → F) (t : T → F) (c : H → C → F) :
    (∑ j ∈ ps, ∑ h ∈ hs, ∑ i ∈ ts, ∑ k ∈ cs, p j * t i * c h k * v j h) =
      (∑ i ∈ ts, t i) * ∑ h ∈ hs, (∑ k ∈ cs, c h k) * ∑ j ∈ ps, p j * v j h := by
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun h _ => ?_
  rw [← mul_assoc, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  simp only [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum,sum_mul]
  exact sum_congr rfl fun k _ => by ring

end Akita.TerminalTiles
