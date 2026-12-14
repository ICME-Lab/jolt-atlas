import Akita.WeightedRound
import Akita.Entry

/-! I0156. Pair equal-height trees at their bottom layer or concatenate
linear reads in the high coordinates. A root alone does not authenticate
either child. These identities do not assume any denominator is invertible. -/
namespace Akita.PairedTrees
open Finset TreeEndpoints LowProjection RowCheck
open Suffix (bound Q)

variable {F I : Type*} [Field F] {n : ℕ}

/--
id: F0752
from: [I0156]
keywords: [grand product, lookup forest, interleaving]

Multiplying adjacent factors from two lists gives the product of their two roots.
-/
theorem scalarRoot (s : Finset I) (a b : I → F) (z : F) :
    (∏ i ∈ s, (z-a i)*(z-b i)) = (∏ i ∈ s, (z-a i)) * ∏ i ∈ s, (z-b i) := by
  rw [prod_mul_distrib]

/--
id: F0753
from: [I0156]
keywords: [LogUp-GKR, fraction merge, interchange law]

A two-by-two exchange of the inner pairs leaves both fraction coordinates unchanged, even at a pole.
-/
theorem exchange (a b c d : F × F) :
    join (join a b) (join c d) = join (join a c) (join b d) := by
  apply Prod.ext <;> simp only [join] <;> ring

inductive Tree (α : Type*) where
  | leaf (i : α)
  | node (l r : Tree α)

def reduce (f : I → F × F) : Tree I → F × F
  | .leaf i => f i
  | .node l r => join (reduce f l) (reduce f r)

/--
id: F0754
from: [I0156, F0753]
keywords: [LogUp-GKR, paired trees, fraction root]

For any shared binary shape, merging at corresponding leaves and merging only the roots give the same pair.
-/
theorem fractionRoot (t : Tree I) (a b : I → F × F) :
    reduce (fun i => join (a i) (b i)) t = join (reduce a t) (reduce b t) := by
  induction t with
  | leaf i => rfl
  | node l r il ir =>
    simp only [reduce, il, ir]
    exact exchange ..

/--
id: F0755
from: [I0156]
keywords: [fraction sum, ambiguous read, cancellation counterexample]

Opposite nonzero numerator changes can preserve a merged pair and alter both children.
-/
theorem ambiguous (a b d : F) (hd : d ≠ 0) :
    join (a+d,1) (b-d,1) = join (a,1) (b,1) ∧ a+d ≠ a ∧ b-d ≠ b := by
  refine ⟨?_, by simpa using hd, ?_⟩
  · apply Prod.ext <;> simp only [join]
    ring
  · intro h
    apply hd
    linear_combination -h

/--
id: F0756
from: [I0156, F0406]
keywords: [linear projection, terminal pair, multilinear interpolation]

Each coordinate of an interleaved fraction evaluation interpolates the two original projections at the same remaining point.
-/
theorem terminal (s : Finset I) (w : I → F) (a b : I → F × F) (t : F) :
    (∑ i ∈ s, w i * (line t (a i) (b i)).1,
     ∑ i ∈ s, w i * (line t (a i) (b i)).2) =
    line t (∑ i ∈ s, w i * (a i).1, ∑ i ∈ s, w i * (a i).2)
           (∑ i ∈ s, w i * (b i).1, ∑ i ∈ s, w i * (b i).2) := by
  apply Prod.ext
  · exact commute s w (fun i => (a i).1) (fun i => (b i).1) t
  · exact commute s w (fun i => (a i).2) (fun i => (b i).2) t

/--
id: F0757
from: [I0156, F0617]
keywords: [interactive soundness, separate reads, fresh challenge]

After two scalar discrepancies are fixed, if either is nonzero, one fresh uniform coefficient hides them with probability at most one over the field size.
-/
theorem twoClaims [Fintype F] [DecidableEq F] (a b x y : F) (h : a ≠ x ∨ b ≠ y)
    (accepted : Finset F) (ok : ∀ t ∈ accepted, a + t*b = x + t*y) :
    bound (Q F) 1 accepted := by
  refine Entry.merge (a-x) (b-y) (by simpa [sub_ne_zero] using Or.symm h) accepted ?_
  intro t ht
  linear_combination ok t ht

/--
id: F0758
from: [I0156, F0114]
keywords: [grand product, equality weights, batched read]

A shifted terminal read on the high coordinates can charge the shift once and distribute its mixing coefficient among the original leaf values.
-/
theorem highRead (z r : F) (x : Fin n → F) (a : Row n → F) :
    r * (z - ∑ i, (z - a i) * eqWeight x i) =
    ∑ i, (r * eqWeight x i) * a i := by
  have h : (∑ i, z * eqWeight x i) = z := neg_add_eq_zero.mp (cancellation z x) |>.symm
  simp_rw [sub_mul, sum_sub_distrib]
  rw [h, sub_sub_cancel, mul_sum]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0759
from: [I0156]
keywords: [LogUp-GKR, projected curvature, common pole]

A common pole cancels in both denominator differences of the projected bilinear term of a fraction round.
-/
theorem pole (a b c d j k l m z r : F) :
    proj r (join ((k,z-b) - (j,z-a)) ((m,z-d) - (l,z-c))) =
      (k-j)*(c-d)+(a-b)*(m-l)+r*((a-b)*(c-d)) := by
  simp only [proj, join, Prod.fst_sub, Prod.snd_sub]
  ring

def wire (d b : ℕ) := d + 2*d*b + ∑ i ∈ range (b-1), (1+2*i)

/--
id: F0760
from: [I0156]
keywords: [communication cost, weighted sumcheck, product tree]

Count the root, the two children at every level and the equality messages for coordinate width d and positive depth b+1.
-/
theorem fields (d b : ℕ) : wire d (b+1) = d + 2*d*(b+1) + b^2 := by
  have h : ∑ i ∈ range b, (1+2*i) = b^2 := by
    induction b with
    | zero => simp
    | succ b ih =>
      rw [sum_range_succ, ih]
      ring
  simp [wire, h]

/--
id: F0761
from: [I0156, F0760]
keywords: [communication cost, paired trees, batched GKR]

Count fields saved by pairing two scalar trees, pairing two fraction trees and grouping four scalar trees of the same positive depth.
-/
theorem saving (b : ℕ) :
    2 * wire 1 (b+1) = wire 1 (b+2) + b^2 ∧
    2 * wire 2 (b+1) = wire 2 (b+2) + (b+1)^2 ∧
    4 * wire 1 (b+1) = wire 1 (b+3) + (3*b^2+2*b+1) := by
  change 2 * wire 1 (b+1) = wire 1 (b+1+1) + b^2 ∧
    2 * wire 2 (b+1) = wire 2 (b+1+1) + (b+1)^2 ∧
    4 * wire 1 (b+1) = wire 1 (b+2+1) + (3*b^2+2*b+1)
  rw [fields, fields, fields, fields, fields]
  constructor
  · ring
  constructor <;> ring

/--
id: F0762
from: [I0156]
keywords: [memory footprint, LogUp-GKR, implicit leaves]

The non-root levels of a paired tree with implicit leaves contain exactly twice the original leaf count minus two entries.
-/
theorem workspace (b : ℕ) : (∑ i ∈ range b, 2^(i+1) : ℕ) + 2 = 2*2^b := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [sum_range_succ, add_right_comm, ih, pow_succ]
    ring

/--
id: F0763
from: [I0156]
keywords: [causal attention, gap remainder, domain size]

Four residual chunks or sixteen tail chunks match the largest scalar tree. For positive padded heights the second range slice matches the gap remainders exactly at 1024.
-/
theorem dimensions (t : ℕ) :
    4 * (4 * 1024 * t) = 128 * 128 * t ∧
    16 * (8 * 128 * t) = 128 * 128 * t ∧
    (0 < t → (64 * 128 * t = 8 * t^2 ↔ t = 1024)) := by
  refine ⟨by ring, by ring, fun ht => ⟨fun h => ?_, fun h => by rw [h]; decide⟩⟩
  have e : 8192 * t = (8*t)*t := by linear_combination h
  have := Nat.eq_of_mul_eq_mul_right ht e
  omega

end Akita.PairedTrees
