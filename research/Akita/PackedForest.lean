import Akita.PairedTrees
import Akita.ChannelCut

/-! I0169. A single scalar tree can have several consumers with different
local points. Fractions always keep their two coordinates. -/
namespace Akita.PackedForest
open Finset LowProjection TreeEndpoints
open QuotientReads (weight)
local notation "ev" => QuotientReads.bind

variable {F I : Type*} [Field F]

/--
id: F0918
from: [I0169, F0763]
keywords: [dyadic calls, alignment, divisibility]

Calls with no smaller dyadic width have total length divisible by the next width.
-/
theorem aligned (m : ℕ) (lengths : List ℕ) (h : ∀ n ∈ lengths, m ≤ n) :
    2^m ∣ (lengths.map (fun n => (2:ℕ)^n)).sum := by
  induction lengths with
  | nil => simp
  | cons n ns ih =>
    simp only [List.map_cons, List.sum_cons]
    exact dvd_add (pow_dvd_pow 2 (h n (by simp))) (ih fun k hk => h k (by simp [hk]))

/--
id: F0919
from: [I0169, F0918]
keywords: [dyadic block, boundary, power of two]

An aligned dyadic interval with size dividing the capacity cannot straddle its boundary.
-/
theorem fits (size start cap : ℕ) (a : size ∣ start) (b : size ∣ cap) (h : start < cap) :
    start + size ≤ cap := by
  have d : size ∣ cap - start := Nat.dvd_sub b a
  have := Nat.le_of_dvd (by omega : 0 < cap - start) d
  omega

/--
id: F0920
from: [I0169, F0784]
keywords: [multilinear evaluation, equality polynomial, little-endian ordering, high address]

Little-endian equality weights split at the high address of each aligned call.
-/
theorem factorWeight (xs ys : List F) (k i : ℕ) (hi : i < 2^xs.length) :
    weight (xs ++ ys) (2^xs.length*k+i) = weight xs i * weight ys k := by
  induction xs generalizing i with
  | nil =>
    simp only [List.length_nil, pow_zero] at hi
    have : i = 0 := by omega
    simp [this, weight]
  | cons r xs ih =>
    rw [List.length_cons, pow_succ'] at hi
    rw [List.cons_append, List.length_cons, pow_succ',
        show 2*2^xs.length*k=2*(2^xs.length*k) by ring, weight, weight,
        show (2*(2^xs.length*k)+i)%2 = i%2 by omega,
        show (2*(2^xs.length*k)+i)/2 = 2^xs.length*k+i/2 by omega,
        ih (i/2) (by omega), mul_assoc]

structure Call (F : Type*) where
  lo : List F
  hi : List F
  index : ℕ

def layout (x : List F) : ℕ → List (Call F) → Prop
  | pos, [] => pos = 2^x.length
  | pos, c :: cs => x = c.lo ++ c.hi ∧ pos = 2^c.lo.length*c.index ∧
      layout x (pos + 2^c.lo.length) cs

def read (a : ℕ → F) (c : Call F) := weight c.hi c.index * ev c.lo a c.index

/--
id: F0921
from: [I0169, F0784, F0920]
keywords: [aligned call, weighted projection, local read]

One consumer reads a complete local table and receives one high-bit coefficient.
-/
theorem block (a : ℕ → F) (c : Call F) (x : List F) (pos : ℕ)
    (hx : x = c.lo ++ c.hi) (hp : pos = 2^c.lo.length*c.index) :
    (∑ i ∈ range (2^c.lo.length), weight x (pos+i) * a (pos+i)) = read a c := by
  subst x pos
  rw [read, QuotientReads.dense, mul_sum]
  refine sum_congr rfl fun i hi => ?_
  rw [factorWeight _ _ _ _ (mem_range.mp hi)]
  ring

/--
id: F0922
from: [I0169, F0784, F0921]
keywords: [dyadic partition, mixed terminal, multilinear evaluation]

A partition into calls of unequal lengths gives exactly the original terminal read.
-/
theorem stitch (a : ℕ → F) (x : List F) (cs : List (Call F)) (ok : layout x 0 cs) :
    ev x a 0 = (cs.map (read a)).sum := by
  have aux (pos : ℕ) (ds : List (Call F)) (h : layout x pos ds) :
      (∑ i ∈ range pos, weight x i * a i) + (ds.map (read a)).sum =
      ∑ i ∈ range (2^x.length), weight x i * a i := by
    induction ds generalizing pos with
    | nil => simp [show pos = 2^x.length from h]
    | cons c ds ih =>
      obtain ⟨hx,hp,rest⟩ := h
      rw [List.map_cons, List.sum_cons, ← add_assoc, ← block a c x pos hx hp, ← sum_range_add]
      exact ih _ rest
  rw [QuotientReads.dense]
  simpa using (aux 0 cs ok).symm

def root (z : F) (a : ℕ → F) (c : Call F) :=
  ∏ i ∈ range (2^c.lo.length), (z - a (2^c.lo.length*c.index+i))

/--
id: F0923
from: [I0169, F0752]
keywords: [grand product, heterogeneous lookup, histogram boundary]

Contiguous calls at one pole preserve the full grand product, including zero factors.
-/
theorem roots (a : ℕ → F) (z : F) (x : List F) (cs : List (Call F)) (ok : layout x 0 cs) :
    (∏ i ∈ range (2^x.length), (z - a i)) = (cs.map (root z a)).prod := by
  have aux (pos : ℕ) (ds : List (Call F)) (h : layout x pos ds) :
      (∏ i ∈ range pos, (z - a i)) * (ds.map (root z a)).prod =
      ∏ i ∈ range (2^x.length), (z - a i) := by
    induction ds generalizing pos with
    | nil => simp [show pos = 2^x.length from h]
    | cons c ds ih =>
      obtain ⟨_,hp,rest⟩ := h
      rw [List.map_cons, List.prod_cons, ← mul_assoc, root, ← hp, ← prod_range_add]
      exact ih _ rest
  simpa using (aux 0 cs ok).symm

/--
id: F0924
from: [I0169, F0785]
keywords: [signed quotient, affine offset, multilinear interpolation]

A constant offset in the signed quotient representation survives every round.
-/
theorem affine (g q : ℕ → F) (base shift : F) (xs : List F) (k : ℕ) :
    ev xs (fun i => g i - base * (q i + shift)) k =
      ev xs g k - base * (ev xs q k + shift) := by
  induction xs generalizing g q with
  | nil => rfl
  | cons r rs ih =>
    simp only [QuotientReads.bind]
    rw [← ih]
    apply congrArg (fun a => ev rs a k)
    funext j
    unfold mix
    ring

/--
id: F0925
from: [I0169, F0758, F0924]
keywords: [affine key, gap remainder, linear target]

One mixed target can move all fixed gap terms to the right and keep one signed quotient coefficient per call.
-/
theorem remainder (s : Finset I) (w g q : I → F) (base shift lhs target : F) :
    (lhs + ∑ i ∈ s, w i * (g i - base*(q i + shift)) = target) ↔
      lhs + ∑ i ∈ s, (-w i * base) * q i =
        target - ∑ i ∈ s, w i * (g i - base*shift) := by
  rw [eq_sub_iff_add_eq, add_assoc, ← sum_add_distrib]
  have h : ∀ i, w i * (g i - base * (q i + shift)) =
      -w i * base * q i + w i * (g i - base*shift) := by intro i; ring
  simp_rw [h]

/--
id: F0926
from: [I0169, F0925]
keywords: [unbound gap, cancellation counterexample, signed quotient]

An unconstrained gap can mask any change of quotient in the mixed relation.
-/
theorem compensate (g q base shift d : F) (hd : d ≠ 0) :
    g + base*d - base*(q + d + shift) = g - base*(q + shift) ∧ q + d ≠ q := by
  exact ⟨by ring, by simpa using hd⟩

/--
id: F0927
from: [I0169, F0784]
keywords: [sumcheck, endpoint reuse, dot product]

The two Boolean endpoint sums of the first dot product round determine the transmitted gap.
-/
theorem gap (n : ℕ) (f : ℕ → F) :
    ∑ i ∈ range (2*n), f i =
      (∑ i ∈ range n, f (2*i)) + ∑ i ∈ range n, f (2*i+1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ, sum_range_succ, sum_range_succ, ih, sum_range_succ, sum_range_succ]
    ring

/--
id: F0928
from: [I0169, F0759, F0794]
keywords: [key pair, high bit, projected curvature]

At an additional high coordinate the projected curvature of two key pairs uses their affine blend.
-/
theorem curvature (xs : List F) (a : ℕ → F) (r : F) :
    ev (xs ++ [r]) a 0 = mix r (ev xs a 0) (ev xs a 1) := by
  rw [ChannelCut.append]
  rfl

/--
id: F0929
from: [I0169, F0756]
keywords: [LogUp-GKR, numerator, denominator, shared target]

Scale each of the two layer contributions, including the shared target, by its own high weight.
-/
theorem blended (r u v : F) (x y claim : F × F) :
    let diff := fun t : F × F => u * (t.1 - claim.1) + v * (t.2 - claim.2)
    (1-r)*diff x + r*diff y = diff (line r x y) := by
  simp only [line, mix]
  ring

/--
id: F0930
from: [I0169, F0929]
keywords: [interpolation, fraction, counterexample]

Interpolating the fractions as values would be incorrect even when all denominators are nonzero.
-/
theorem ratios :
    let r : ℚ := 1/2
    let a := line r (1,1) (1,2)
    a.1 / a.2 = 2/3 ∧ mix r 1 (1/2) = 3/4 ∧ a.1 / a.2 ≠ mix r 1 (1/2) := by
  norm_num [line, mix]

/--
id: F0931
from: [I0169, F0757]
keywords: [fresh challenge, conditional soundness, shared coordinate]

The discrimination bound for the two fixed errors uses one fresh field element, even for a shared point.
-/
theorem errors [Fintype F] [DecidableEq F] (a b : F) (h : a ≠ 0 ∨ b ≠ 0)
    (accepted : Finset F) (ok : ∀ r ∈ accepted, (1-r)*a + r*b = 0) :
    Suffix.bound (Suffix.Q F) 1 accepted := by
  have hn : a ≠ 0 ∨ b-a ≠ 0 := by
    by_cases ha : a = 0
    · exact Or.inr (by simpa [ha] using h.resolve_left (by simp [ha]))
    · exact Or.inl ha
  apply PairedTrees.twoClaims a (b-a) 0 0 hn
  intro r hr
  linear_combination ok r hr

def fields (d n : ℕ) := d + 2*d*n + (n-1)^2

/--
id: F0932
from: [I0169, F0760]
keywords: [product tree, communication, field count]

Field counts for the two endpoint widths at every positive height.
-/
theorem cost (d n : ℕ) : PairedTrees.wire d (n+1) = fields d (n+1) := by
  rw [PairedTrees.fields]
  simp [fields]

/--
id: F0933
from: [I0169, F0932, O0032]
keywords: [Qwen3-0.6B, tree packing, message reduction, quotient reads]

Exact message reductions at height 1024 before variable opening sizes.
-/
theorem exampleCosts :
    let s := fields 1
    let f := fields 2
    let perBlock := 14*s 24 - (3*s 26 + s 25)
    16*4*perBlock = 347584 ∧ 16*perBlock = 86896 ∧
    16*(14*f 24 - 7*f 25) = 64512 ∧
    16*(5*perBlock + (14*f 24 - 7*f 25)) = 498992 ∧
    28*8*1024^2*16 = (3758096384 : ℕ) := by
  decide

end Akita.PackedForest
