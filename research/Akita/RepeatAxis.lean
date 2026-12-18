import Akita.AlignedRuns
import Akita.PrivateCuts
import Akita.LabelScatter

/-! I0758. Two orders for the query and coefficient factors. Each
distinct key keeps its own slot. These lemmas treat terminal reads,
not products of independent readings. -/
namespace Akita.RepeatAxis
open Finset LowProjection
open QuotientReads (weight)
local notation "ev" => QuotientReads.bind
variable {F B I J : Type*} [Field F] [Field B]

/--
id: F5625
from: [I0756, F0920, F1140]
keywords: [query chunk, aligned block, virtual address, partition of unity]

In a binary chunk, all low coordinates of a repeated factor cancel.
-/
theorem chunk (x y : List F) (p : ℕ) (v : F) :
    (∑ i ∈ range (2^x.length), weight (x++y) (2^x.length*p+i)*v) =
      weight y p * v := by
  rw [← sum_mul]
  congr 1
  calc
    _ = ∑ i ∈ range (2^x.length), weight x i * weight y p :=
      sum_congr rfl fun i hi => PackedForest.factorWeight _ _ _ _ (mem_range.mp hi)
    _ = _ := by rw [← sum_mul, CutForest.mass, one_mul]

/--
id: F5626
from: [I0758, F5600]
keywords: [query selector, key order, run transpose, pointwise product]

Swapping run and copy order preserves a contraction against distinct
key factors. A repeated selector may carry any label coefficient.
-/
theorem transpose (s : Finset I) (t : Finset J) (a q : I → F) (k : I → J → F) :
    (∑ i ∈ s, a i*q i*(∑ j ∈ t, k i j)) =
      ∑ j ∈ t, ∑ i ∈ s, a i*q i*k i j := by
  simp only [mul_sum]
  rw [sum_comm]

/--
id: F5627
from: [I0758, F5600, F5626]
keywords: [contraction, key-dependent value, correlated product, counterexample]

Even a two-key run cannot replace a pointwise product by multiplying
the sums of its two operands.
-/
theorem separate :
    ∃ a b c d : ℚ, a*c+b*d ≠ (a+b)*(c+d) :=
  ⟨1,0,0,1,by norm_num⟩

/--
id: F5628
from: [I0758, F2556]
keywords: [local order, class block, alignment, virtual repetition]

Earlier blocks have no smaller exponent. Their physical lengths,
expanded lengths and lengths restricted to the same class all align.
-/
theorem starts (a m : ℕ) (s : List (ℕ × ℕ)) (h : ∀ v ∈ s, a ≤ v.1) :
    2^a ∣ (s.map (fun v => (2:ℕ)^v.1)).sum ∧
    2^a ∣ (s.map (fun v => (2:ℕ)^v.1*v.2)).sum ∧
    2^a ∣ (s.map (fun v => if v.2=m then (2:ℕ)^v.1 else 0)).sum := by
  refine ⟨?_, AlignedRuns.aligned a s h, ?_⟩
  · simpa [List.map_map,Function.comp_def] using
      AlignedRuns.aligned a (s.map fun v => (v.1,1))
        (by
          intro z hz
          obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hz
          exact h t ht)
  · simpa [List.map_map,Function.comp_def,mul_ite] using
      AlignedRuns.aligned a (s.map fun v => (v.1,if v.2=m then 1 else 0))
        (by
          intro z hz
          obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hz
          exact h t ht)

/--
id: F5629
from: [I0758, F0784, F5612]
keywords: [high address, Boolean point, little-endian, selector]

The public high address selects exactly one block, over any field.
-/
theorem corner (n p : ℕ) (h : p < 2^n) (v : ℕ → F) :
    ev (PrivateCuts.digits n p) v 0 = v p := by
  induction n generalizing p v with
  | zero =>
    have : p=0 := by norm_num at h; omega
    simp [this,PrivateCuts.digits,QuotientReads.bind]
  | succ n ih =>
    rw [pow_succ] at h
    rw [PrivateCuts.digits,QuotientReads.bind,ih (p/2) (by omega)]
    split_ifs with k
    · simp [mix,show 2*(p/2)=p by omega]
    · simp [mix,show 2*(p/2)+1=p by omega]

/--
id: F5630
from: [I0758, F0794, F5611, F5629]
keywords: [private run, high address, partial evaluation, untrusted digits]

Append the high bits of a local block index to the low point.
Even untrusted digits give the actual fold over just this block.
-/
theorem selected (e : B →+* F) (top : B) (bits : List B) (x : List F)
    (d p : ℕ) (len : bits.length = x.length+d) (hp : p < 2^d) :
    (PrivateCuts.read e top bits (x++PrivateCuts.digits d p)).1 =
      ev x (fun i => e (PrivateCuts.mask top bits i).1) p := by
  have sz (n k : ℕ) : (PrivateCuts.digits n k : List F).length = n := by
    induction n generalizing k with
    | zero => rfl
    | succ n ih => simp [PrivateCuts.digits,ih]
  rw [(PrivateCuts.replay e top bits (x++PrivateCuts.digits d p)
    (by rw [List.length_append,sz,len])).1,ChannelCut.append,corner d p hp]

/--
id: F5631
from: [I0758, F0784, F2560, F5630]
keywords: [run transpose, virtual terminal, private coefficient, local block, multiplicity]

At virtual block k repeat the values in local block p exactly m
times. The high interval and one local private read give the whole
contribution. No digit, ordering or power-of-two multiplicity
assumption is needed beyond the geometry of this block.
-/
theorem repeated (e : B →+* F) (top : B) (bits : List B) (x y : List F)
    (d p k m : ℕ) (len : bits.length = x.length+d) (hp : p < 2^d)
    (fit : k+m ≤ 2^y.length) :
    (∑ j ∈ range m, ∑ i ∈ range (2^x.length),
      weight (x++y) (2^x.length*(k+j)+i) *
        e (PrivateCuts.mask top bits (2^x.length*p+i)).1) =
      (AlignedRuns.pref y (k+m)-AlignedRuns.pref y k)*
        (PrivateCuts.read e top bits (x++PrivateCuts.digits d p)).1 := by
  rw [AlignedRuns.run x y k m fit (fun i => e (PrivateCuts.mask top bits
      (2^x.length*p+i)).1),selected e top bits x d p len hp]
  simp only [QuotientReads.dense,mul_zero,zero_add]

/--
id: F5632
from: [I0758, E05355]
keywords: [current mass, honest row, local alphabet, multiplicity cap]

Nonnegative masses allow a width-specific alphabet for an honest
run. No bound on a malformed individual coefficient follows.
-/
theorem alphabet (s : Finset I) (u : Finset I) (h : u ⊆ s) (x : I → ℕ)
    (m a budget : ℕ) (size : u.card=m) (pos : 0<m)
    (each : ∀ i ∈ u, x i=a) (cap : (∑ i ∈ s, x i) ≤ budget) :
    a ≤ budget/m := by
  apply (Nat.le_div_iff_mul_le pos).mpr
  calc
    a*m = ∑ _i ∈ u, a := by rw [sum_const,smul_eq_mul,size,mul_comm]
    _ = ∑ i ∈ u, x i := sum_congr rfl fun i hi => (each i hi).symm
    _ ≤ ∑ i ∈ s, x i := sum_le_sum_of_subset h
    _ ≤ _ := cap

end Akita.RepeatAxis
