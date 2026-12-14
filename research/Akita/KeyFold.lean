import Akita.PairedTrees

/-! I0158. Factor the first bottom coefficient in the key direction.
All algebraic statements concern supplied evaluations, with arbitrary
challenges. The schedule still consumes the same two child claims. -/
namespace Akita.KeyFold
open Finset TreeEndpoints LowProjection SharedBins

variable {F I : Type*} [Field F]

def leaf (s v o b z u : F) : F × F := (s * (v-o) + b, z-u)

/--
id: F0773
from: [I0158]
keywords: [affine interpolation, projected values, attention output]

In one query row, interpolate two projected values before applying the row coefficients and interpolate the denominator using the quotient difference.
-/
theorem folded (s a b o e z u v r : F) :
    line r (leaf s a o e z u) (leaf s b o e z v) =
      (s * (mix r a b - o) + e, z-u + r * (u-v)) := by
  apply Prod.ext <;> simp only [leaf, line, mix] <;> ring

/--
id: F0774
from: [I0158, F0759]
keywords: [LogUp-GKR, projected curvature, quotient difference, shared pole]

For consecutive key slots in the same query row, both output offsets and the common pole cancel from the projected quadratic coefficient.
-/
theorem projected (s t a b c d o p e f z u v x y r : F) :
    proj r (join (leaf s b o e z v - leaf s a o e z u)
                 (leaf t d p f z y - leaf t c p f z x)) =
    s*(b-a)*(x-y) + t*(d-c)*(u-v) + r*((u-v)*(x-y)) := by
  unfold leaf
  rw [PairedTrees.pole]
  ring

/--
id: F0775
from: [I0158, F0774]
keywords: [split-eq, row contraction, projected weights, sumcheck]

On any set of regular key pairs the three row factors can be applied after the signed difference sums.
-/
theorem byRow (cols : Finset I) (s t ρ : F)
    (w a b c d u v x y : I → F) (o p e f z : F) :
    (∑ i ∈ cols, w i * proj ρ
      (join (leaf s (b i) o e z (v i) - leaf s (a i) o e z (u i))
            (leaf t (d i) p f z (y i) - leaf t (c i) p f z (x i)))) =
    s * (∑ i ∈ cols, w i * (b i-a i) * (x i-y i)) +
    t * (∑ i ∈ cols, w i * (d i-c i) * (u i-v i)) +
    ρ * ∑ i ∈ cols, w i * ((u i-v i)*(x i-y i)) := by
  simp only [projected, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0776
from: [I0158]
keywords: [causal mask, adjacent keys, rectangle, row boundary]

The low and high intervals of adjacent key pairs leave exactly the possible crossing of the two query rows.
-/
theorem directions (r j : ℕ) :
    (j < (r+1)/2 ↔ 2*j+1 ≤ r) ∧ (r/2+1 ≤ j ↔ r < 2*j) ∧
    ((r+1)/2 ≤ j ∧ j < r/2+1 ↔ 2*j = r) := by omega

/--
id: F0777
from: [I0158]
keywords: [causal attention, reversed keys, mirror symmetry]

Reversing the complete even-width rectangle exchanges the two positions of the corresponding reversed pair.
-/
theorem mirror (t j : ℕ) (h : 2*j+1 < t) (even : t%2 = 0) :
    t-1-2*j = 2*(t/2-1-j)+1 ∧ t-1-(2*j+1) = 2*(t/2-1-j) := by omega

/--
id: F0778
from: [I0158]
keywords: [selected key, reversed positions, diagonal swap]

There is only one candidate pair for a given selected key in the reversed rectangle.
-/
theorem winner (t j p : ℕ) (h : 2*j+1 < t) (hp : p < t) :
    (t-1-2*j = p ∨ t-1-(2*j+1) = p) ↔ j = (t-1-p)/2 := by omega

/--
id: F0779
from: [I0158, F0778]
keywords: [exception count, causal attention, adjacent layers]

At most three column pairs in a row need the general formula for a boundary or either of the two selected keys.
-/
theorem exceptions (t r p q : ℕ) (hp : p < t) (hq : q < t) (bad : Finset ℕ)
    (h : ∀ j ∈ bad, 2*j+1 < t ∧
      (2*j = r ∨ (t-1-2*j = p ∨ t-1-(2*j+1) = p) ∨
       (t-1-2*j = q ∨ t-1-(2*j+1) = q))) : bad.card ≤ 3 := by
  have sub : bad ⊆ {r/2, (t-1-p)/2, (t-1-q)/2} := by
    intro j hj
    obtain ⟨ht,hj'⟩ := h j hj
    simp only [mem_insert, mem_singleton]
    rw [winner t j p ht hp, winner t j q ht hq] at hj'
    omega
  refine (card_le_card sub).trans ?_
  exact (card_insert_le ..).trans (Nat.succ_le_succ ((card_insert_le ..).trans
    (Nat.succ_le_succ (card_singleton _).le)))

/--
id: F0780
from: [I0158]
keywords: [16-bit range, signed differences, product bound]

The product of differences of two pairs of unsigned 16-bit words has magnitude below two to the power 32.
-/
theorem shortProduct (a b c d : ℤ) (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (hc : 0 ≤ c ∧ c < 65536) (hd : 0 ≤ d ∧ d < 65536) :
    |(a-b)*(c-d)| < 2^32 := by
  have e : |a-b| ≤ 65535 := by rw [abs_le]; omega
  have f : |c-d| ≤ 65535 := by rw [abs_le]; omega
  rw [abs_mul]
  exact lt_of_le_of_lt (mul_le_mul e f (abs_nonneg _) (by decide)) (by decide)

/--
id: F0781
from: [I0158]
keywords: [accumulator bound, signed integer, delayed modular reduction]

Summing at most 512 products of a canonical coordinate and a signed multiplier of magnitude below two to the power 32 stays within 105 magnitude bits.
-/
theorem capacity (s : Finset I) (v d : I → ℤ) (size : s.card ≤ 512)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hd : ∀ i ∈ s, |d i| < 2^32) :
    |∑ i ∈ s, v i*d i| < 2^105 := by
  calc
    _ ≤ ∑ i ∈ s, |v i*d i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^64-1)*(2^32-1) := by
      refine sum_le_sum fun i hi => ?_
      have := hv i hi
      have := hd i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^64-1)*(2^32-1)) := by simp
    _ < 2^105 := by omega

/--
id: F0782
from: [I0158, F0518]
keywords: [pseudo-Mersenne reduction, wide accumulator, fp64]

One high-word reduction puts the magnitude within the existing bound on delayed reduction for the Akita prime.
-/
theorem wide (n : ℕ) (h : n < 2^105) :
    reduce (shrink n) = n % RoundTie.P := by
  have small : shrink n < 2^80 := by unfold shrink; omega
  rw [(lateReduction _ small).2]
  have eq : n = shrink n + RoundTie.P * (n/2^64) := by unfold shrink RoundTie.P; omega
  exact ((congrArg (fun a => a % RoundTie.P) eq).trans (Nat.add_mul_mod_self_left ..)).symm

/--
id: F0783
from: [I0158, F0782]
keywords: [signed accumulation, ZMod, fp64]

Restoring the sign after reducing the magnitude gives the original integer in the prime field.
-/
theorem signed (z : ℤ) (h : |z| < 2^105) :
    let f : ZMod RoundTie.P := reduce (shrink z.natAbs)
    (if z < 0 then -f else f) = (z : ZMod RoundTie.P) := by
  rw [abs_lt] at h
  have hi : z.natAbs < 2^105 := by omega
  dsimp only
  rw [wide _ hi, ZMod.natCast_mod]
  split
  · rw [← Int.cast_natCast, show (z.natAbs : ℤ) = -z by omega, Int.cast_neg, neg_neg]
  · rw [← Int.cast_natCast, show (z.natAbs : ℤ) = z by omega]

end Akita.KeyFold
