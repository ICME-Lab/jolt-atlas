import Akita.Panels

/-! I0176. The public setup is an indexed stream. Assume the compiler
gives a correct lane-sparse expansion of one direct query. -/
namespace Akita.PublicPages
open Finset
variable {F I : Type*} [Field F]

def dot (m c : ℕ → F) (d r : ℕ) := ∑ j ∈ range d, c j * m (d*r+j)

def lane (l a : ℕ) (w : ℕ → F) (r : ℕ) := if r%l=a then w (r/l) else 0

/--
id: F0991
from: [I0176, F0458]
keywords: [rectangular flattening, row layout, linear combination]

An arbitrary number of adjacent lanes covers the flat domain once.
-/
theorem rectangle (n l : ℕ) (f : ℕ → F) :
    ∑ r ∈ range (n*l), f r = ∑ i ∈ range n, ∑ a ∈ range l, f (l*i+a) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.succ_mul, sum_range_add, ih, sum_range_succ, Nat.mul_comm l n]

/--
id: F0992
from: [I0176, F0991]
keywords: [sparse lane, stride, index weight, direct contribution]

An index table on one lane is equivalent to its zero extension on the whole row domain.
-/
theorem sparse (n l a : ℕ) (ha : a < l) (w v : ℕ → F) :
    (∑ i ∈ range n, w i * v (l*i+a)) =
      ∑ r ∈ range (n*l), lane l a w r * v r := by
  rw [rectangle]
  refine sum_congr rfl fun i _ => ?_
  have hl : 0 < l := by omega
  rw [sum_eq_single_of_mem a (mem_range.mpr ha)]
  · simp [lane,Nat.mod_eq_of_lt ha,Nat.mul_add_div hl,Nat.div_eq_of_lt ha]
  · intro b hb h
    simp [lane,Nat.mod_eq_of_lt (mem_range.mp hb),h]

/--
id: F0993
from: [I0176]
keywords: [prefix restriction, zero padding, dot product]

A certified zero suffix can be omitted regardless of the public coefficients.
-/
theorem zeroTail (n k : ℕ) (hk : k ≤ n) (w v : ℕ → F)
    (support : ∀ i, k ≤ i → i < n → w i = 0) :
    (∑ i ∈ range n, w i * v i) = ∑ i ∈ range k, w i * v i := by
  symm
  refine sum_subset (range_mono hk) ?_
  intro i hi miss
  rw [support i (le_of_not_gt (mt mem_range.mpr miss)) (mem_range.mp hi), zero_mul]

/--
id: F0994
from: [I0176, F0458]
keywords: [page partition, summation order, partial page]

One page of sixty-four complete rows can serve every term at once. A last incomplete page counts only its live rows.
-/
theorem byPage (n : ℕ) (s : Finset I) (f : I → ℕ → F) :
    (∑ t ∈ s, ∑ i ∈ range n, f t i) =
    ∑ p ∈ range ((n+63)/64), ∑ t ∈ s, ∑ i ∈ range n with i/64=p, f t i := by
  symm
  rw [sum_comm]
  refine sum_congr rfl fun t _ => ?_
  apply sum_fiberwise_of_maps_to
  intro i hi
  simp only [mem_range] at *
  omega

/--
id: F0995
from: [I0176, F0993, F0994]
keywords: [page sampling, public matrix, coefficient contraction, linear functional]

Given correct page samples and support bounds, the page scan equals the complete dot products of a direct setup query.
-/
theorem stream (n k : ℕ) (hk : k ≤ n) (s : Finset I)
    (c w : I → ℕ → F) (m : ℕ → F) (page : ℕ → ℕ → F)
    (sample : ∀ p r j, r < k → r/64=p → j < 64 →
      page p (64*(r%64)+j) = m (64*r+j))
    (support : ∀ t ∈ s, ∀ i, k ≤ i → i < n → w t i = 0) :
    (∑ t ∈ s, ∑ r ∈ range n, w t r * dot m (c t) 64 r) =
    ∑ p ∈ range ((k+63)/64), ∑ t ∈ s, ∑ r ∈ range k with r/64=p,
      w t r * dot (page p) (c t) 64 (r%64) := by
  calc
    _ = ∑ t ∈ s, ∑ r ∈ range k, w t r * dot m (c t) 64 r :=
      sum_congr rfl fun t ht => zeroTail n k hk (w t) (dot m (c t) 64) (support t ht)
    _ = _ := by
      rw [byPage k s (fun t r => w t r * dot m (c t) 64 r)]
      refine sum_congr rfl fun p _ => sum_congr rfl fun t _ => sum_congr rfl fun r hr => ?_
      apply congrArg (w t r * ·)
      unfold dot
      exact sum_congr rfl fun j hj => by
        rw [sample p r j (mem_range.mp (mem_filter.mp hr).1) (mem_filter.mp hr).2 (mem_range.mp hj)]

/--
id: F0996
from: [I0176, F0992, F0995]
keywords: [Akita, sparse setup contribution, page scan, lane projection]

For native terms of differing lane counts on the same flat domain, the bounded scan recovers their joint value without a dense lane mask.
-/
theorem complete (n k : ℕ) (hk : k ≤ n) (s : Finset I)
    (l a count : I → ℕ) (fit : ∀ t ∈ s, count t * l t = n) (valid : ∀ t ∈ s, a t < l t)
    (c w : I → ℕ → F) (m : ℕ → F) (page : ℕ → ℕ → F)
    (sample : ∀ p r j, r < k → r/64=p → j < 64 →
      page p (64*(r%64)+j) = m (64*r+j))
    (support : ∀ t ∈ s, ∀ i, k ≤ i → i < n → lane (l t) (a t) (w t) i = 0) :
    (∑ t ∈ s, ∑ i ∈ range (count t), w t i * dot m (c t) 64 (l t*i+a t)) =
    ∑ p ∈ range ((k+63)/64), ∑ t ∈ s, ∑ r ∈ range k with r/64=p,
      lane (l t) (a t) (w t) r * dot (page p) (c t) 64 (r%64) := by
  rw [← stream n k hk s c (fun t => lane (l t) (a t) (w t)) m page sample support]
  exact sum_congr rfl fun t ht => by
    have h := sparse (count t) (l t) (a t) (valid t ht) (w t) (dot m (c t) 64)
    rw [fit t ht] at h
    exact h

/--
id: F0997
from: [I0176]
keywords: [coefficient offset, global row address, setup page]

A 4,096-element page of width-64 rows uses the same flattened coefficient address as the global stream.
-/
theorem offset (p r j : ℕ) (h : r/64=p) :
    4096*p + (64*(r%64)+j) = 64*r+j := by omega

/--
id: F0998
from: [I0176]
keywords: [lane offset, counterexample, stride]

A generic stride need not divide the page height. Resetting the selector at the boundary then changes the weight. This example does not assert that Akita currently uses stride three.
-/
theorem wrongLocal :
    lane 3 1 (fun _ => (1:ℚ)) 64 ≠ lane 3 1 (fun _ => (1:ℚ)) (64%64) := by
  norm_num [lane]

/--
id: F0999
from: [I0176]
keywords: [deferred verification, ordered pending claims, exact equality]

If the entire ordered list matches the locally checked pairs and each computed value is correct, the exported obligations equal the direct evaluations.
-/
theorem close {Q X : Type*} (direct checked : Q → X) (qs : List Q)
    (log : List (Q × X)) (evaluated : ∀ q ∈ qs, checked q = direct q)
    (same : log = qs.map fun q => (q,checked q)) :
    log = qs.map fun q => (q,direct q) := by
  rw [same]
  exact List.map_congr_left fun q hq => by rw [evaluated q hq]

/--
id: F1000
from: [I0176]
keywords: [omitted obligation, empty log, counterexample]

Checking only the entries received can accept an empty list when one query is required.
-/
theorem missed {Q X : Type*} (q : Q) (direct : Q → X) :
    (∀ (v : Q × X), v ∈ ([] : List (Q × X)) → v.2 = direct v.1) ∧
    ([] : List (Q × X)) ≠ [q].map (fun t => (t,direct t)) := by simp

end Akita.PublicPages
