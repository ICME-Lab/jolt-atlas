import Akita.KeyFold

/-! I0159. The coefficient along the quotient planes stays fixed during
the time and channel rounds. Keep the original plane order at the exit. -/
namespace Akita.QuotientReads
open Finset LowProjection

variable {F I : Type*} [Field F]

def bind : List F → (ℕ → F) → ℕ → F
  | [], a => a
  | r :: rs, a => bind rs (fun i => mix r (a (2*i)) (a (2*i+1)))

def weight : List F → ℕ → F
  | [], _ => 1
  | r :: rs, i => (if i%2 = 0 then 1-r else r) * weight rs (i/2)

/--
id: F0784
from: [I0159]
keywords: [multilinear evaluation, equality polynomial, little-endian ordering, affine interpolation]

Folding consecutive pairs from the low bit up equals one read with the product of the corresponding equality factors, even on a partial prefix.
-/
theorem dense (rs : List F) (x : ℕ → F) (k : ℕ) :
    bind rs x k = ∑ i ∈ range (2^rs.length), weight rs i * x (2^rs.length*k+i) := by
  have pairs (n : ℕ) (f : ℕ → F) :
      ∑ i ∈ range (2*n), f i = ∑ j ∈ range n, (f (2*j) + f (2*j+1)) := by
    induction n with
    | zero => simp
    | succ n ih => rw [Nat.mul_succ, sum_range_succ, sum_range_succ, ih, sum_range_succ, add_assoc]
  induction rs generalizing x with
  | nil => simp [bind, weight]
  | cons r rs ih =>
    rw [bind, ih, List.length_cons, pow_succ', pairs]
    refine sum_congr rfl fun j _ => ?_
    rw [weight, weight, if_pos (show 2*j%2=0 by omega),
      if_neg (show ¬(2*j+1)%2=0 by omega), show 2*j/2=j by omega, show (2*j+1)/2=j by omega,
      show 2*2^rs.length*k+2*j=2*(2^rs.length*k+j) by ring,
      show 2*2^rs.length*k+(2*j+1)=2*(2^rs.length*k+j)+1 by ring]
    unfold mix
    ring

/--
id: F0785
from: [I0159, F0406]
keywords: [plane projection, affine commutation, sumcheck prefix]

A plane contraction commutes with the entire sequence of coordinate bindings, including an arbitrary next evaluation coordinate.
-/
theorem early (s : Finset I) (w : I → F) (x : I → ℕ → F) (rs : List F) (k : ℕ) :
    bind rs (fun j => project s w (fun i => x i j)) k =
      project s w (fun i => bind rs (x i) k) := by
  induction rs generalizing x with
  | nil => rfl
  | cons r rs ih =>
    simp only [bind]
    simp_rw [← commute]
    exact ih (fun i j => mix r (x i (2*j)) (x i (2*j+1)))

/--
id: F0786
from: [I0159, F0785]
keywords: [linear combination, two projections, quotient planes, sumcheck]

At every suffix the gap and denominator coefficients need two projections, regardless of the number of quotient planes.
-/
theorem two (s : Finset I) (u v : I → F) (x : I → ℕ → F) (rs : List F) (k : ℕ) (a b : F) :
    ∑ i ∈ s, bind rs (x i) k * (u i*a + v i*b) =
      bind rs (fun j => project s u (fun i => x i j)) k * a +
      bind rs (fun j => project s v (fun i => x i j)) k * b := by
  rw [early, early, project, project, sum_mul, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0787
from: [I0159, F0784, F0785]
keywords: [individual evaluations, common opening point, plane projection]

The individual quotient values recomputed at the final point give the very same projection as the single surviving cell.
-/
theorem close (s : Finset I) (u : I → F) (x : I → ℕ → F) (rs : List F) :
    bind rs (fun j => project s u (fun i => x i j)) 0 =
      project s u (fun i => ∑ j ∈ range (2^rs.length), weight rs j * x i j) := by
  rw [early]
  simp only [dense, Nat.mul_zero, Nat.zero_add]

/--
id: F0788
from: [I0159]
keywords: [equality polynomial, non-injective projection, small integers, kernel]

Two distinct non-Boolean equality reads can both vanish on nonzero short words. They do not specify the original individual plane values.
-/
theorem lost :
    let v := fun a b : ℚ => mix b (mix a 4 (-2)) (mix a (-2) 1)
    v (2/3) (1/3) = 0 ∧ v (1/3) (2/3) = 0 ∧ v 1 1 = 1 := by
  norm_num [mix]

/--
id: F0789
from: [I0159, F0781]
keywords: [signed accumulation, 16-bit words, 96-bit bound]

A signed 16-bit dot product of up to 131072 terms per coordinate fits in 96 magnitude bits, including the most negative word.
-/
theorem small (s : Finset I) (v d : I → ℤ) (size : s.card ≤ 131072)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hd : ∀ i ∈ s, |d i| ≤ 32768) :
    |∑ i ∈ s, v i*d i| < 2^96 := by
  calc
    _ ≤ ∑ i ∈ s, |v i*d i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^64-1)*32768 := by
      refine sum_le_sum fun i hi => ?_
      have := hv i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (hd i hi) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^64-1)*32768) := by simp
    _ < 2^96 := by omega

/--
id: F0790
from: [I0159, F0789, F0783]
keywords: [signed dot product, ZMod, pseudo-Mersenne reduction]

The signed reduction already used for the key pairs also applies to every full individual read.
-/
theorem canonical (s : Finset I) (v d : I → ℤ) (size : s.card ≤ 131072)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hd : ∀ i ∈ s, |d i| ≤ 32768) :
    let z := ∑ i ∈ s, v i*d i
    let f : ZMod RoundTie.P := SharedBins.reduce (SharedBins.shrink z.natAbs)
    (if z < 0 then -f else f) = (z : ZMod RoundTie.P) := by
  exact KeyFold.signed _ (lt_trans (small s v d size hv hd) (by decide))

/--
id: F0791
from: [I0159]
keywords: [quotient planes, sumcheck, pair count, memory footprint]

At 1024 positions the two projections replace 64 planes in all 17 rounds. The two scans each read all signed quotient words.
-/
theorem costs :
    (28*64*(131072-1) : ℕ) = 234879232 ∧
    (28*2*(131072-1) : ℕ) = 7339976 ∧
    (28*2*131072*16 : ℕ) = 117440512 ∧
    (28*64*(131072/8)*16 : ℕ) = 469762048 ∧
    (2*28*64*131072*2 : ℕ) = 939524096 := by decide

end Akita.QuotientReads
