import Akita.PackedForest
import Akita.Multiplicities

/-! I0172. The original row weight is fixed before the auxiliary group.
The shift is uniform per leaf of the folded rectangle. There is no
support assumption on the witnesses and no bound on the claimed counts. -/
namespace Akita.LateResidues
open Finset Suffix
variable {I F : Type*} [Field F]

section Rational
variable [DecidableEq F]

def fiber (s : Finset I) (u : I → F) (a : F) := s.filter fun i => u i = a
def bins (s : Finset I) (u w : I → F) (a : F) := ∑ i ∈ fiber s u a, w i
def mass (s : Finset I) (u : I → F) (a : F) := ((fiber s u a).card : F)
def pad (d : Finset F) (x : F → F) (a : F) := if a ∈ d then x a else 0
def poles (s : Finset I) (u : I → F) (d : Finset F) := s.image u ∪ d

/--
id: F0949
from: [I0172]
keywords: [weighted aggregation, repeated key, linear query, lookup]

A linear query of the grouped weights reads the original entries with all their repetitions.
-/
theorem regroup (s : Finset I) (u w : I → F) (d : Finset F) (cover : ∀ i ∈ s, u i ∈ d)
    (e : F → F) :
    (∑ i ∈ s, w i * e (u i)) = ∑ a ∈ d, bins s u w a * e a := by
  rw [← sum_fiberwise_of_maps_to cover (fun i => w i * e (u i))]
  refine sum_congr rfl fun a _ => ?_
  rw [bins, sum_mul]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

/--
id: F0950
from: [I0172]
keywords: [multiplicity, common shift, zero weight, padding]

Zero weights and padding still contribute their multiplicity to the shift.
-/
theorem shifted (s : Finset I) (u w : I → F) (μ a : F) :
    bins s u (fun i => w i + μ) a = bins s u w a + μ * mass s u a := by
  simp [bins, sum_add_distrib, mass, nsmul_eq_mul, mul_comm]

/--
id: F0951
from: [I0172, F0949, F0950]
keywords: [weighted lookup, rational identity, completeness]

The honest numerator and denominator give the shifted sum including every occupied and empty table row.
-/
theorem honest (s : Finset I) (u w : I → F) (d : Finset F) (cover : ∀ i ∈ s, u i ∈ d)
    (z μ : F) :
    (∑ i ∈ s, (w i + μ) / (z - u i)) =
      ∑ a ∈ d, (bins s u w a + μ * mass s u a) / (z-a) := by
  simp only [div_eq_mul_inv]
  rw [regroup s u (fun i => w i + μ) d cover (fun a => (z-a)⁻¹)]
  simp_rw [shifted]

/--
id: F0952
from: [I0172]
keywords: [zero extension, full table, rational identity]

Extending the two submitted arrays by zero leaves the table side unchanged.
-/
theorem extend (d t : Finset F) (h : d ⊆ t) (c m : F → F) (z μ : F) :
    (∑ a ∈ d, (c a + μ * m a) / (z-a)) =
      ∑ a ∈ t, (pad d c a + μ * pad d m a) / (z-a) := by
  calc
    _ = ∑ a ∈ d, (pad d c a + μ * pad d m a) / (z-a) :=
          sum_congr rfl fun a ha => by simp [pad, ha]
    _ = _ := sum_subset h fun a _ ha => by simp [pad, ha]

/--
id: F0953
from: [I0172, F0951, F0952]
keywords: [partial fractions, common support, residue error]

Both rational expressions can be compared on the union of keys, even with out-of-table entries.
-/
theorem compare (s : Finset I) (u w : I → F) (d : Finset F) (c m : F → F) (z μ : F)
    (h : (∑ i ∈ s, (w i + μ) / (z - u i)) = ∑ a ∈ d, (c a + μ * m a) / (z-a)) :
    (∑ a ∈ poles s u d, (bins s u w a - pad d c a) / (z-a)) +
      μ * (∑ a ∈ poles s u d, (mass s u a - pad d m a) / (z-a)) = 0 := by
  rw [honest s u w (poles s u d) (fun _ hi => mem_union_left _ (mem_image_of_mem u hi)),
      extend d (poles s u d) subset_union_right c m] at h
  rw [mul_sum, ← sum_add_distrib]
  apply Eq.trans _ (sub_eq_zero.mpr h)
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun a _ => by ring

/--
id: F0954
from: [I0172, F0666, F0949]
keywords: [membership, missing key, characteristic, exponential read]

Missing keys force a count discrepancy below the characteristic. Otherwise a wrong exponential read forces a weight discrepancy.
-/
theorem discrepancy {p : ℕ} [CharP F p] (s : Finset I) (u w : I → F)
    (small : s.card < p) (d : Finset F) (c m e : F → F)
    (bad : (∃ i ∈ s, u i ∉ d) ∨
      (∑ i ∈ s, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a) :
    ∃ a ∈ poles s u d, bins s u w a - pad d c a ≠ 0 ∨ mass s u a - pad d m a ≠ 0 := by
  by_cases h : ∀ i ∈ s, u i ∈ d
  · have wrong := bad.resolve_left fun ⟨i,hi,miss⟩ => miss (h i hi)
    rw [regroup s u w d h] at wrong
    by_contra! hzero
    apply wrong
    refine sum_congr rfl fun a ha => ?_
    have eq := sub_eq_zero.mp (hzero a (mem_union_right _ ha)).1
    rw [eq, pad, if_pos ha]
  · push Not at h
    obtain ⟨i,hi,miss⟩ := h
    refine ⟨u i, mem_union_left _ (mem_image_of_mem u hi), Or.inr ?_⟩
    rw [pad, if_neg miss, sub_zero, mass]
    exact Poles.missing (p := p) _ ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,
      lt_of_le_of_lt (card_filter_le _ _) small⟩

/--
id: F0955
from: [I0172, F0667, F0953, F0954]
keywords: [LogUp, interactive soundness, mixed numerator, pole count]

For fixed witnesses and two independent draws, membership and the unshifted weighted read share one distinct-pole budget.
-/
theorem risk [Fintype F] {p : ℕ} [CharP F p] (s : Finset I) (u w : I → F)
    (small : s.card < p) (d : Finset F) (c m e : F → F)
    (bad : (∃ i ∈ s, u i ∉ d) ∨
      (∑ i ∈ s, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a)
    (accept : Finset (F × F))
    (ok : ∀ t ∈ accept, t.1 ∉ poles s u d)
    (valid : ∀ t ∈ accept, (∑ i ∈ s, (w i + t.2) / (t.1 - u i)) =
      ∑ a ∈ d, (c a + t.2 * m a) / (t.1 - a)) :
    bound (Q F) (poles s u d).card accept := by
  obtain ⟨a,ha,ne⟩ := discrepancy s u w small d c m e bad
  exact Poles.risk _ (fun j => bins s u w j - pad d c j)
    (fun j => mass s u j - pad d m j) a ha ne accept ok
    (fun t ht => compare s u w d c m _ _ (valid t ht))

omit [Field F] in
/--
id: F0956
from: [I0172]
keywords: [full support, distinct keys, union bound]

A false witness can use distinct keys, so use the number of leaves plus the full table for a uniform bound.
-/
theorem cardinality (s : Finset I) (u : I → F) (d : Finset F) :
    (poles s u d).card ≤ s.card + d.card :=
  (card_union_le _ _).trans (Nat.add_le_add card_image_le (le_refl _))

end Rational

/--
id: F0957
from: [I0172]
keywords: [transcript order, shift, counterexample]

With a known shift, changing a residue and a count in tandem preserves every mixed numerator.
-/
theorem earlyShift (c m μ : F) :
    c - μ + μ * (m + 1) = c + μ*m ∧ m+1 ≠ m := by
  exact ⟨by ring, by simp⟩

/--
id: F0958
from: [I0172]
keywords: [transcript order, pole, counterexample]

With a known pole, two artificial weights can cancel in the fraction and change the exponential read.
-/
theorem earlyPole (z a b x y : F) (ha : z ≠ a) (hb : z ≠ b)
    (wrong : (z-a)*x ≠ (z-b)*y) :
    (z-a)/(z-a) + (b-z)/(z-b) = 0 ∧ (z-a)*x + (b-z)*y ≠ 0 := by
  rw [show b-z = -(z-b) by ring, neg_div, div_self (sub_ne_zero.mpr ha),
      div_self (sub_ne_zero.mpr hb), neg_mul, ← sub_eq_add_neg, ← sub_eq_add_neg]
  exact ⟨by simp, sub_ne_zero.mpr wrong⟩

/--
id: F0959
from: [I0172]
keywords: [fraction tree, cross product, denominator, inversion]

The two reductions have the same value precisely when their cross products match away from both pole sets.
-/
theorem cross (x y a b : F) (ha : a ≠ 0) (hb : b ≠ 0) :
    x/a = y/b ↔ x*b = y*a := div_eq_div_iff ha hb

/--
id: F0960
from: [I0172]
keywords: [sumcheck, quadratic, exponential lookup, mixed terminal]

The unshifted exponential claim and the shifted fraction leaf share a single quadratic sum.
-/
theorem two (d : Finset I) (c m e eq : I → F) (μ r : F) :
    (∑ i ∈ d, e i * c i) + r * (∑ i ∈ d, eq i * (c i + μ * m i)) =
      ∑ i ∈ d, ((e i + r*eq i) * c i + r*μ*eq i * m i) := by
  rw [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

open LowProjection
local notation "ev" => QuotientReads.bind

/--
id: F0961
from: [I0172, F0924]
keywords: [centered digit, affine offset, multilinear interpolation]

A digit evaluation needs a single affine offset, including at non-Boolean points.
-/
theorem decode (a b : F) (v : ℕ → F) (x : List F) (k : ℕ) :
    ev x (fun i => a * (v i + b)) k = a * (ev x v k + b) := by
  induction x generalizing v with
  | nil => rfl
  | cons r x ih =>
    simp only [QuotientReads.bind]
    rw [← ih]
    apply congrArg (fun q => ev x q k)
    funext i
    unfold mix
    ring

def value : List F → F
  | [] => 0
  | x :: xs => x + 2 * value xs

/--
id: F0962
from: [I0172]
keywords: [affine index, fraction tree, multilinear evaluation, little-endian order]

The denominator on the public side is affine in the little-endian point.
-/
theorem index (x : List F) (z w : F) (k : ℕ) :
    ev x (fun i => z - w * (i:F)) k = z - w * (value x + 2^x.length * (k:F)) := by
  induction x generalizing z w with
  | nil => simp [QuotientReads.bind, value]
  | cons r x ih =>
    rw [QuotientReads.bind]
    have h : (fun j : ℕ => mix r (z - w * (↑(2*j) : F)) (z - w * (↑(2*j+1) : F))) =
        fun j : ℕ => z-w*r - (w*2) * (j:F) := by
      funext j
      unfold mix
      push_cast
      ring
    rw [h, ih, value, List.length_cons, pow_succ]
    ring

/--
id: F0963
from: [I0172, F0655]
keywords: [exponential lookup, repeated rows, high address bits]

Evaluating the exponential table skips all four unused low address bits.
-/
theorem exponential (a b c d : F) (x : List F) (e : ℕ → F) :
    ev (a :: b :: c :: d :: x) (fun i => e (i/16)) 0 = ev x e 0 := by
  simp only [QuotientReads.bind]
  apply congrArg (fun q => ev x q 0)
  funext j
  have h (k : ℕ) (lo : 16*j ≤ k) (hi : k < 16*j+16) : k/16 = j := by omega
  simp (disch := omega) only [h, mix, sub_self, mul_zero, add_zero]

def limb (x : ℤ) := x % 65536 - 32768

/--
id: F0964
from: [I0172]
keywords: [signed 16-bit integer, canonical field coefficient, limb decomposition]

The centered encoding fits signed sixteen-bit planes and exactly reconstructs a canonical coefficient.
-/
theorem split (x : ℤ) (hx : 0 ≤ x ∧ x < 2^64) :
    -32768 ≤ limb x ∧ limb x < 32768 ∧
    limb x + 32768 + 65536 * (limb (x/65536) + 32768 + 65536 *
      (limb (x/65536^2) + 32768 + 65536 * (limb (x/65536^3) + 32768))) = x := by
  unfold limb
  omega

/--
id: F0965
from: [I0172]
keywords: [honest multiplicity, count, 32-bit integer, centered digit]

Two centered planes cover every honest count even if all entries share a key.
-/
theorem counts (x : ℤ) (hx : 0 ≤ x ∧ x ≤ 28*8*1024^2) :
    limb x + 32768 + 65536 * (limb (x/65536) + 32768) = x := by
  unfold limb
  omega

/--
id: F0966
from: [I0172, F0955, F0956]
keywords: [pole count, concrete error, shared attention, extension field]

The three padded heights all fit the characteristic. At the largest height the isolated pole budget lies between one in 2^101 and one in 2^100.
-/
theorem size :
    28*8*1024^2 < 18446744073709551557 ∧
    28*8*1024^2 + 65536 = 234946560 ∧
    (234946560:ℚ) / (18446744073709551557^2) < 1/2^100 ∧
    1/(2:ℚ)^101 < 234946560 / (18446744073709551557^2) := by norm_num

/--
id: F0967
from: [I0172, F0932]
keywords: [communication cost, fraction tree, state table, Akita commitment]

One depth-sixteen fraction tree, the commitment, an unshifted value, two quadratic samples per round and ten terminal values cost a fixed number of bytes.
-/
theorem cost :
    let fields := PackedForest.fields 2 16 + 1 + 2*16 + 10
    256 + 16*fields = 5600 ∧ 10*65536*2 = 1310720 ∧ 32*65536*2 = 4194304 := by decide

end Akita.LateResidues
