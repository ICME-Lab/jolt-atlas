import Akita.ProductLeaves
import Akita.RootInterval
import Akita.Residue
import Akita.PairedTrees

/-! I0165. A row supplies eight short words to the state commitment.
The attention proof constrains four more low words by their expressions. -/
namespace Akita.NormRows

open Finset

def word (a : ℤ) := 0 ≤ a ∧ a < 65536
def checked (a : ℤ) := ∃ lo hi : ℤ, word lo ∧ word hi ∧
  ((a - 65536*hi : ℤ) : ZMod RoundTie.P) = (lo : ZMod RoundTie.P)

/--
id: F0841
from: [I0165, F0332, F0672]
keywords: [RMSNorm, QK energy, sum of squares, coordinate bound]

The 128 signed coordinates of a query or key give an energy in the required interval.
-/
theorem energy (x : Fin 128 → ℤ) (hx : ∀ i, |x i| ≤ 2^23) (i : Fin 128) :
    x i^2 ≤ ∑ j, x j^2 ∧ (∑ j, x j^2) ≤ 2^53 := by
  constructor
  · exact single_le_sum (f := fun j => x j^2) (fun j _ => sq_nonneg _) (mem_univ i)
  calc
    _ ≤ ∑ _ : Fin 128, (2^23:ℤ)^2 :=
      sum_le_sum fun j _ => by
        rw [← sq_abs (x j)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hx j) _
    _ = _ := by norm_num

/--
id: F0842
from: [I0165, F0669]
keywords: [overlapping limbs, redundant radix, operand bound, unsigned word]

The redundant radix bounds the reconstructed operands for every accepted limb tuple.
-/
theorem caps (a b c d : ℤ) (ha : word a) (hb : word b) (hc : word c) (hd : word d) :
    0 ≤ a+2^14*b ∧ a+2^14*b < 2^31 ∧ 0 ≤ c+2^8*d ∧ c+2^8*d < 2^25 := by
  unfold word at *
  omega

/--
id: F0843
from: [I0165, F0842]
keywords: [integer root, reciprocal rounding, radix decomposition]

Canonical honest values fit in the overlapping radices.
-/
theorem pack (h q : ℤ) (hh : 0 ≤ h ∧ h ≤ 2^29) (hq : 0 ≤ q ∧ q < 2^24) :
    word (h%16384) ∧ word (h/16384) ∧ word (q%256) ∧ word (q/256) ∧
      h = h%16384+2^14*(h/16384) ∧ q = q%256+2^8*(q/256) := by
  unfold word
  omega

/--
id: F0844
from: [I0165, F0825]
keywords: [virtual low word, high limb, range witness]

A 32-bit unsigned distance always has an honest high limb and a virtual low limb.
-/
theorem encode (a : ℤ) (h : 0 ≤ a ∧ a < 2^32) : checked a := by
  refine ⟨a%65536, a/65536, ?_, ?_, ?_⟩
  · unfold word
    omega
  · unfold word
    omega
  · rw [show a-65536*(a/65536) = a%65536 by omega]

/--
id: F0845
from: [I0165, F0058, F0844]
keywords: [integer lift, Fp64, modular wraparound, virtual word]

Valid low and high words lift a bounded field distance to an actual nonnegative integer.
-/
theorem decode (a : ℤ) (ha : |a| ≤ 2^62) (hc : checked a) : 0 ≤ a ∧ a < 2^32 := by
  obtain ⟨l, h, hl, hh, e⟩ := hc
  unfold word at hl hh
  rw [abs_le] at ha
  have z := Parity.no_wrap (M := 2^62 + 2^32)
    (show |a - 65536*h| ≤ _ by rw [abs_le]; omega)
    (show |l| ≤ _ by rw [abs_le]; omega) (by decide) e
  omega

def A (s h : ℤ) := 32*s+4295-h^2
def B (s h : ℤ) := 2*h-A s h
def C (h q : ℤ) := 2^31+h-2*q*h
def D (h q : ℤ) := 2*h-1-C h q

/--
id: F0846
from: [I0165, F0842, F0845]
keywords: [RMSNorm, modular wraparound, square root, division comparison]

No comparison can wrap around the Fp64 prime under the checked operand bounds.
-/
theorem safe (s h q : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^53)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25) :
    |A s h| ≤ 2^62 ∧ |B s h| ≤ 2^62 ∧ |C h q| ≤ 2^62 ∧ |D h q| ≤ 2^62 := by
  have u := pow_le_pow_left₀ hh.1 (show h ≤ 2^31-1 by omega) 2
  have v := sq_nonneg h
  have w := mul_nonneg (show 0 ≤ 2*q by omega) hh.1
  have r := mul_le_mul (show 2*q ≤ 2^26 by omega) (show h ≤ 2^31 by omega) hh.1 (by decide)
  unfold B D A C
  simp only [abs_le]
  norm_num at u r
  omega

/--
id: F0847
from: [I0165, F0845, F0846]
keywords: [RMSNorm, signed distance, soundness, integer square root]

The two root comparisons and two reciprocal comparisons force the exact Q10 rule.
-/
theorem sound (s h q : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^53)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25)
    (a : checked (A s h)) (b : checked (B s h)) (c : checked (C h q)) (d : checked (D h q)) :
    0 < h ∧ (h^2 ≤ 32*s+4295 ∧ 32*s+4295 < (h+1)^2) ∧ q = (2^31+h)/(2*h) := by
  obtain ⟨e,f,g,k⟩ := safe s h q hs hh hq
  have l := (decode _ e a).1
  have r := (decode _ f b).1
  have u := (decode _ g c).1
  have v := (decode _ k d).1
  unfold B A at r
  unfold A at l
  unfold D C at v
  unfold C at u
  have pos : 0 < h := by omega
  refine ⟨pos, ⟨by omega, by nlinarith⟩, ?_⟩
  have hp : 0 < 2*h := by omega
  apply le_antisymm ((Int.le_ediv_iff_mul_le hp).mpr (by linarith))
  have : (2^31+h)/(2*h) < q+1 := (Int.ediv_lt_iff_lt_mul hp).mpr (by linarith)
  omega

/--
id: F0848
from: [I0165, F0843, F0844]
keywords: [completeness, Q10 normalization, reciprocal, four inequalities]

Honest integer roots and rounded reciprocals fit and satisfy every range check.
-/
theorem complete (s h : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^53) (hn : 0 ≤ h)
    (root : h^2 ≤ 32*s+4295 ∧ 32*s+4295 < (h+1)^2) :
    let q := (2^31+h)/(2*h)
    h ≤ 2^29 ∧ (0 ≤ q ∧ q < 2^24) ∧ checked (A s h) ∧ checked (B s h) ∧
      checked (C h q) ∧ checked (D h q) := by
  have lo : 65 ≤ h := by
    by_contra! bad
    have := pow_le_pow_left₀ (show 0 ≤ h+1 by omega) (show h+1 ≤ 65 by omega) 2
    linarith [root.2]
  have hi : h ≤ 2^29 := by
    by_contra! bad
    have := pow_le_pow_left₀ (show (0:ℤ) ≤ 2^29+1 by decide) (show 2^29+1 ≤ h by omega) 2
    linarith [root.1]
  have hp : 0 < 2*h := by omega
  generalize hq : (2^31+h)/(2*h) = q
  have u : q*(2*h) ≤ 2^31+h := (Int.le_ediv_iff_mul_le hp).mp hq.ge
  have v : 2^31+h < (q+1)*(2*h) := (Int.ediv_lt_iff_lt_mul hp).mp (by omega)
  have nn : 0 ≤ q := by rw [← hq]; exact Int.ediv_nonneg (by omega) hp.le
  have cap : q < 2^24 := by
    rw [← hq]
    exact (Int.ediv_lt_iff_lt_mul hp).mpr (by linarith)
  refine ⟨hi, ⟨nn,cap⟩, encode _ ?_, encode _ ?_, encode _ ?_, encode _ ?_⟩
  all_goals simp only [A, B, C, D]
  all_goals constructor <;> nlinarith [root.1, root.2]

/--
id: F0849
from: [I0165, F0674, F0841, F0847]
keywords: [scaled activation, byte remainder, QK gain, integer bound]

The validated scale meets the original per-coordinate bound needed by the byte-remainder proof.
-/
theorem coordinate (s h q x : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^53) (hx : x^2 ≤ s)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25)
    (a : checked (A s h)) (b : checked (B s h)) (c : checked (C h q)) (d : checked (D h q)) :
    2*|x| ≤ h ∧ |x*q| ≤ 2^30 := by
  obtain ⟨pos,root,scale⟩ := sound s h q hs hh hq a b c d
  exact Residue.selfBound x (8*s) h q (by omega) (by omega) pos (by constructor <;> linarith [root.1,root.2]) scale

/--
id: F0850
from: [I0165, F0711]
keywords: [floor quotient, hyperbola method, 16-bit code, reciprocal rounding]

A short code can identify the multiplier alone by using the small side of a reciprocal pair.
-/
theorem index (h : ℕ) (hh : 65 ≤ h) :
    let q := (2^31+h)/(2*h)
    let i := if h < 32768 then h+32704 else q
    i < 65472 ∧ (if i ≤ 32768 then i else (2^31+(i-32704))/(2*(i-32704))) = q := by
  dsimp only
  split
  · rw [if_neg (by omega), Nat.add_sub_cancel]
    omega
  · have e : (2^31+h)/(2*h) < 32769 := (Nat.div_lt_iff_lt_mul (by omega)).mpr (by omega)
    rw [if_pos (by omega)]
    omega

/--
id: F0851
from: [I0165, F0715, F0850]
keywords: [R16, scale interval, counterexample, energy label]

Equal multipliers can occur more than one R16 span apart, so the short scale code alone cannot specify both 16-bit distances.
-/
theorem wide :
    let h := RootInterval.root 32 1000000000
    let k := RootInterval.root 32 1000065536
    (2^31+h)/(2*h) = (2^31+k)/(2*k) ∧ 1000000000+65535 < 1000065536 := by
  have x : RootInterval.root 32 1000000000 = 178885 := by
    unfold RootInterval.root
    exact Nat.le_antisymm (Nat.le_of_lt_succ (Nat.sqrt_lt'.mpr (by decide))) (Nat.le_sqrt'.mpr (by decide))
  have y : RootInterval.root 32 1000065536 = 178891 := by
    unfold RootInterval.root
    exact Nat.le_antisymm (Nat.le_of_lt_succ (Nat.sqrt_lt'.mpr (by decide))) (Nat.le_sqrt'.mpr (by decide))
  dsimp only
  rw [x, y]
  decide

variable {F I J : Type*} [Field F]

/--
id: F0852
from: [I0165, F0716]
keywords: [linear combination, virtual slacks, normalization, row equation]

Only the difference of the first two weights multiplies the QK energy in a terminal read.
-/
theorem separate (s h q a b c d : F) :
    a*(32*s+4295-h^2)+b*(2*h-(32*s+4295-h^2))+c*(2^31+h-2*q*h)+d*(2*h-1-(2^31+h-2*q*h)) =
      32*(a-b)*s + (a-b)*(4295-h^2) + 2*b*h + (c-d)*(2^31+h-2*q*h) + d*(2*h-1) := by ring

/--
id: F0853
from: [I0165, F0406, F0852]
keywords: [terminal claim, scale projection, hidden multiplier, reduction]

Removing the unknown scale terms from the attention endpoint leaves one linear claim on the row planes.
-/
theorem carry (s : Finset I) (t : Finset J) (w x : I → F) (a q : I → J → F)
    (b : J → F) (v r : F)
    (h : v = r + ∑ i ∈ s, w i*x i*(∑ j ∈ t, b j*(a i j*q i j))) :
    v-r = ∑ i ∈ s, ∑ j ∈ t, (w i*x i*a i j*b j)*q i j := by
  rw [h, add_sub_cancel_left]
  refine sum_congr rfl fun _ _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0854
from: [I0165, F0723, F0853]
keywords: [separable weights, sumcheck, verifier time, tensor product]

A product of a channel coefficient and a time coefficient has a factored read at the state point.
-/
theorem factors (s : Finset I) (t : Finset J) (w x : I → F) (b y : J → F) :
    (∑ i ∈ s, ∑ j ∈ t, x i*y j*(w i*b j)) =
      (∑ i ∈ s, x i*w i)*(∑ j ∈ t, y j*b j) := by
  rw [sum_mul]
  refine sum_congr rfl fun _ _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0855
from: [I0165, F0757, F0853]
keywords: [batching, two claims, interactive error, linear combination]

Correctness of the independent one-coin combination of the two fixed row claims has the two-claim bound.
-/
theorem combine [Fintype F] [DecidableEq F] (a b x y : F) (h : a ≠ x ∨ b ≠ y)
    (accepted : Finset F) (ok : ∀ t ∈ accepted, a + t*b = x + t*y) :
    Suffix.bound (Suffix.Q F) 1 accepted :=
  PairedTrees.twoClaims a b x y h accepted ok

/--
id: F0856
from: [I0165, F0763, F0840, O0027]
keywords: [histogram size, Akita commitment, signed blocks, Qwen3-0.6B]

All eight row planes fit the state width and the largest first histogram stays below the previous degree threshold.
-/
theorem count :
    28*24 = (672:ℕ) ∧ 28*24 ≤ (1024:ℕ) ∧
    (57*3+8 : ℕ) = 179 ∧ (8*1024*1024*2 : ℕ) = 16777216 ∧
    (7*(200*128*1024+8*1024*1024)+12*1024*1024 : ℕ) = 254803968 ∧
    (254803968 : ℕ) < 2^28 ∧ (28*24*1024*3 : ℕ) = 2064384 := by decide

end Akita.NormRows
