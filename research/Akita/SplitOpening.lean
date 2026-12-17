import Akita.Aligned
import Akita.PackedResponse

/-! I0567. Keep one uncontracted row bit for the native opening.
Pack two different radix-128 planes of a single signed weight. -/
namespace Akita.SplitOpening
open Finset PackedResponse

/--
id: F3823
from: [I0567, F0288, F0289]
keywords: [coefficient packing, split rows, retained axes, order of contractions]

Mixing the blocks after one channel contraction agrees with reading
the channel vector projected at the full row point.
-/
theorem halves {A J P U : Type} [Field A] [Fintype P] [Fintype U]
    (w : Bool → J → P → U → A) (p : P → A) (u : U → A) (j : J) (t : A) :
    WordFold.mix t (Aligned.partialAt w p u false j) (Aligned.partialAt w p u true j) =
      ∑ k, u k * WordFold.mix t (∑ i, p i * w false j i k) (∑ i, p i * w true j i k) := by
  rw [Aligned.exchange,Aligned.exchange]
  unfold WordFold.mix
  rw [← sum_sub_distrib,sum_mul,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3824
from: [I0567, F0292, F3823]
keywords: [coefficient packing, retained partial, information loss]

For every challenge, even at either endpoint, one mixed row alone
leaves a nonzero undetermined pair of partials.
-/
theorem lost {A : Type} [Field A] (t : A) :
    WordFold.mix t 0 0 = WordFold.mix t t (t-1) ∧ (t,t-1) ≠ ((0:A),0) := by
  constructor
  · unfold WordFold.mix
    ring
  · intro h
    have a := congrArg Prod.fst h
    have b := congrArg Prod.snd h
    simp only at a b
    simp [a] at b

def hi (x : ℤ) := (x+64)/128
def lo (x : ℤ) := (x+64)%128-64

/--
id: F3825
from: [I0567, E03992]
keywords: [signed digit, radix 128, centered carry, balanced decomposition]

Both biased digit extractions agree on the entire registered interval.
The upper digit bound uses the source interval.
-/
theorem digits (x : ℤ) (a : -2048 ≤ x) (b : x ≤ 2047) :
    x = lo x + 128*hi x ∧ |lo x| ≤ 64 ∧ |hi x| ≤ 16 ∧
    (x+8256)%128-64 = lo x ∧ (x+8256)/128%128-64 = hi x := by
  simp only [lo,hi,abs_le]
  omega

/--
id: F3826
from: [I0567, F0384, F0385]
keywords: [negacyclic convolution, signed displacement, full ring window]

The expanded signed window implements a rotation even without
compressing the subring positions into a smaller ring.
-/
theorem lookup (i r : ℕ) (n : Bool) (w : ℕ → ℤ) (a : i < 1024) (b : r < 1024) :
    window 1024 w (index 1024 i r n) = shifted 1024 w i r n := by
  have e : index 1024 i r n % 1024 = src 1024 i r ∧
      (1024 ≤ index 1024 i r n ↔ (i < r ↔ n = false)) := by
    cases n <;> simp [index,src] <;> omega
  unfold window shifted
  rw [e.1,if_congr e.2 rfl rfl]
  cases n <;> by_cases h : i < r <;> simp [h]

/--
id: F3827
from: [I0567, F0387]
keywords: [sparse Fold, total variation, signed accumulation, response magnitude]

A bound on the absolute challenge mass applies to either plane
and to every prefix of an expanded list.
-/
theorem mass {I : Type} (s : Finset I) (c x : I → ℤ) (m d : ℤ)
    (bound : ∀ i ∈ s, |x i| ≤ d) (h : ∑ i ∈ s, |c i| ≤ m) (hd : 0 ≤ d) :
    |∑ i ∈ s, c i*x i| ≤ m*d := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  apply le_trans _ (mul_le_mul_of_nonneg_right h hd)
  rw [sum_mul]
  refine sum_le_sum fun i hi => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (bound i hi) (abs_nonneg _)

/--
id: F3828
from: [I0567, F0390, F0391, F0393, F3825, F3827]
keywords: [sparse Fold, two digit planes, signed accumulation, carry correction]

For any expanded support and signed values the packed partial
recovers both digit responses with room in signed 32 bits.
-/
theorem twoPlanes {I : Type} (s : Finset I) (c w : I → ℤ)
    (hw : ∀ i ∈ s, -2048 ≤ w i ∧ w i ≤ 2047) (h : ∑ i ∈ s, |c i| ≤ 511) :
    let z := ∑ i ∈ s, c i * join (lo (w i)) (hi (w i))
    |z| < 2^30 ∧ first z = ∑ i ∈ s, c i * lo (w i) ∧
      second z = ∑ i ∈ s, c i * hi (w i) := by
  let x := ∑ i ∈ s, c i * lo (w i)
  let y := ∑ i ∈ s, c i * hi (w i)
  have a : |x| ≤ 511*64 :=
    mass s c (fun i => lo (w i)) 511 64
      (fun i e => (digits _ (hw i e).1 (hw i e).2).2.1) h (by decide)
  have b : |y| ≤ 511*16 :=
    mass s c (fun i => hi (w i)) 511 16
      (fun i e => (digits _ (hw i e).1 (hw i e).2).2.2.1) h (by decide)
  have p : (∑ i ∈ s, c i * join (lo (w i)) (hi (w i))) = join x y := by
    simp only [← signedJoin]
    simp only [join,sum_add_distrib,← mul_sum,x,y]
  dsimp only
  rw [p]
  change |join x y| < 2^30 ∧ first (join x y) = x ∧ second (join x y) = y
  rw [abs_le] at a b
  simp only [first,second,join,abs_lt]
  omega

/--
id: F3829
from: [I0567, F3827, F3828]
keywords: [sparse Fold, 149 columns, signed response, batch extents]

The 298-block reduction and both extreme per-block masses fit the
long accumulator. No empirical sparsity of either plane is required.
-/
theorem extents :
    (149*2*53*64:ℕ) < 2^20 ∧ (149*2*53*16:ℕ) < 2^18 ∧
    (16*31:ℕ) ≤ 511 ∧ (9*53:ℕ) ≤ 511 ∧
    (149*2*1024*16:ℕ) = 4882432 := by decide

end Akita.SplitOpening
