import Akita.Multiplicities
import Akita.Residue
import Akita.StateWords

/-! I0168. A directory selects whole channels, each containing a
vector of signed high words. Use a virtual difference row only when
both adjacent states have a slot in this channel. -/
namespace Akita.ChannelSlots
open Finset
variable {F : Type*} [Field F] {p n : ℕ}

def digit (a : Bool) (x : ℤ) := if a then x else 0

/--
id: F0903
from: [I0168, F0767]
keywords: [sparse correction, channel directory, missing neighbor, difference bound]

An omitted channel is identically zero. Its neighbor requires
only its individual high-word bound.
-/
theorem singleton (a b : Bool) (h k : ℤ) (mh : |h| ≤ 127) (mk : |k| ≤ 127)
    (joint : a = true → b = true → |k-h| ≤ 127) :
    |digit b k - digit a h| ≤ 127 := by
  cases a <;> cases b <;> simp_all [digit]

/--
id: F0904
from: [I0168, F0669]
keywords: [signed high digit, range table, field lift]

Membership of the shifted word in the 255-row table means exactly
that the original field value is a signed digit of magnitude at most 127.
-/
theorem integer (x : F) (u : ℕ) (hu : u < 255) (e : x + 127 = u) :
    ∃ d : ℤ, |d| ≤ 127 ∧ x = (d:F) := by
  refine ⟨u-127, abs_le.mpr ⟨by omega,by omega⟩, ?_⟩
  push_cast
  exact eq_sub_of_add_eq e

/--
id: F0905
from: [I0168, F0904]
keywords: [integer bound, difference, field characteristic, range check]

With both endpoints bounded, a signed table lookup on their field
difference implies the intended integer difference bound.
-/
theorem difference [CharP F p] (hp : 381 < p) (h k : ℤ)
    (mh : |h| ≤ 127) (mk : |k| ≤ 127) (u : ℕ) (hu : u < 255)
    (e : (k:F) - h + 127 = u) : |k-h| ≤ 127 := by
  obtain ⟨d,hd,he⟩ := integer _ _ hu e
  rw [abs_le] at mh mk hd
  have cast : ((k-h-d : ℤ) : F) = 0 := by push_cast; exact sub_eq_zero.mpr he
  have dvd : (p:ℤ) ∣ k-h-d := (CharP.intCast_eq_zero_iff _ p _).mp cast
  have small : |k-h-d| < (p:ℤ) := abs_lt.mpr ⟨by omega, by omega⟩
  have z := Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _) small ((dvd_abs _ _).mpr dvd)
  rw [abs_eq_zero] at z
  rw [abs_le]
  omega

/--
id: F0906
from: [I0168, F0670, F0671, F0903, F0905]
keywords: [residual update, signed range, overlap, virtual leaf]

Absolute bounds and the overlapping slots suffice for the existing
signed residual update test, including missing and reappearing channels.
-/
theorem update [CharP F p] (hp : 381 < p) (a b : Bool) (h k s t : ℤ)
    (mh : |h| ≤ 127) (mk : |k| ≤ 127) (hs : 0 ≤ s ∧ s < 65536) (ht : 0 ≤ t ∧ t < 65536)
    (joint : a = true → b = true → ∃ u : ℕ, u < 255 ∧ (k:F)-h+127 = u) :
    |Residue.value t (digit b k) - Residue.value s (digit a h)| ≤ 8388607 := by
  refine Residue.delta _ _ _ _ hs ht (singleton _ _ _ _ mh mk ?_)
  intro ah bk
  obtain ⟨u,hu,e⟩ := joint ah bk
  exact difference hp h k mh mk u hu e

variable {I J T R : Type*} [CommRing R]

/--
id: F0907
from: [I0168, F0066, F0772, F0807]
keywords: [multilinear projection, channel sparsity, support directory]

Keeping every original position of a selected channel allows an
arbitrary time projection with only a public channel directory.
-/
theorem project (s : Finset I) (t : Finset T) (present : I → Bool)
    (slot : I → J) (h : J → T → R) (c : I → R) (w : T → R) :
    (∑ i ∈ s, ∑ j ∈ t, (if present i then h (slot i) j else 0)*c i*w j) =
      ∑ i ∈ s with present i, c i * (∑ j ∈ t, h (slot i) j * w j) := by
  rw [sum_filter]
  refine sum_congr rfl fun i _ => ?_
  cases present i
  · simp
  · simp only [↓reduceIte, mul_sum]
    exact sum_congr rfl fun j _ => by ring

/--
id: F0908
from: [I0168, F0907]
keywords: [index collision, injective storage, channel directory]

Public addresses must select distinct slots for complete encoding
of arbitrary channels. A collision forces equality at every position.
-/
theorem collision {V : Type*} (slot : I → J) (h : J → T → V) (a b : I) (same : slot a = slot b) :
    ∀ t, h (slot a) t = h (slot b) t := fun _ => by rw [same]

/--
id: F0909
from: [I0168, F0693]
keywords: [incidence matrix, scatter add, transpose, signed difference]

A single coefficient on each real slot authenticates the direct
leaf and both signed endpoints of every virtual difference.
-/
theorem adjoint (a b : Fin n → Fin n) (h u v : Fin n → R) :
    (∑ j, (u j*h j + v j*(h (b j)-h (a j)))) =
      ∑ j, (u j + Readback.scatter v b j - Readback.scatter v a j)*h j := by
  simp_rw [mul_sub]
  rw [sum_add_distrib, sum_sub_distrib, Readback.gather b, Readback.gather a]
  rw [← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0910
from: [I0168, F0909]
keywords: [virtual difference, separable weights, range lookup]

Shared time weights pass through the signed difference. Inactive
slots may take zero weight without a second commitment to their leaves.
-/
theorem shared (s : Finset T) (w : T → R) (a b : Fin n → Fin n)
    (h : Fin n → T → R) (u v : Fin n → R) :
    (∑ t ∈ s, w t * (∑ j, (u j*h j t + v j*(h (b j) t-h (a j) t)))) =
      ∑ j, (u j + Readback.scatter v b j - Readback.scatter v a j) *
        (∑ t ∈ s, w t*h j t) := by
  have step (t : T) := adjoint a b (fun j => h j t) u v
  simp_rw [step]
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun t _ => by ring

/--
id: F0911
from: [I0168, F0904, F0910]
keywords: [shifted product, signed lookup, affine offset]

The terminal of a shifted product tree returns a read of signed
words after removing exactly one 127, including padding positions.
-/
theorem shift (s : Finset I) (u h : I → R) (unit : ∑ i ∈ s, u i = 1) (z : R) :
    z-127-(∑ i ∈ s, u i * (z-(h i+127))) = ∑ i ∈ s, u i * h i := by
  simp_rw [mul_sub, mul_add]
  rw [sum_sub_distrib,sum_add_distrib,← sum_mul, ← sum_mul,unit]
  ring

/--
id: F0912
from: [I0168, F0907, F0910]
keywords: [transposition, linear combination, sumcheck, channel projection]

All earlier range and terminal reads can move to one fresh point
by transposing the public linear coefficients after fixing their values.
-/
theorem batch (planes : Finset I) (reads : Finset J) (times : Finset T)
    (h : I → T → R) (c : J → I → R) (w : J → T → R) (a : J → R) :
    (∑ j ∈ reads, a j * (∑ i ∈ planes, c j i * (∑ t ∈ times, w j t*h i t))) =
      ∑ i ∈ planes, ∑ t ∈ times, (∑ j ∈ reads, a j*c j i*w j t)*h i t := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring

/--
id: F0913
from: [I0168, F0912]
keywords: [verification cost, tensor product, multilinear weights]

At the new point each public read still factors into a slot dot
product and a time dot product. No product-sized coefficient table is needed.
-/
theorem separable (s : Finset I) (t : Finset T)
    (u c : I → R) (v w : T → R) :
    (∑ i ∈ s, ∑ j ∈ t, u i*v j*(c i*w j)) =
      (∑ i ∈ s, u i*c i) * (∑ j ∈ t, v j*w j) := by
  rw [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun j _ => by ring

/--
id: F0914
from: [I0168, F0912]
keywords: [counterexample, fixed weights, error cancellation]

A single scalar reused without randomization can erase two affected
reads. The same directory does not make their errors identical.
-/
theorem fixed (d x y : R) : (x+d)+(y-d) = x+y := by ring

/--
id: F0915
from: [I0168, F0617, F0914]
keywords: [fresh coefficient, conditional soundness, batched evaluation]

After the messages are fixed, one fresh free coefficient on an
erroneous read has at most one accepting value for fixed other coefficients.
-/
theorem merge [Fintype F] [DecidableEq F] (r d : F) (hd : d ≠ 0)
    (s : Finset F) (ok : ∀ a ∈ s, r + a*d = 0) :
    Suffix.bound (Suffix.Q F) 1 s := Entry.merge r d (.inl hd) s ok

/--
id: F0916
from: [I0168, F0889, F0904]
keywords: [membership, invalid high digit, product identity]

A wrong signed lookup can be analyzed by the existing product
test independently of the openings of the low planes.
-/
theorem invalid (s : Finset I) (t : Finset J) (u : I → F) (m : I → ℕ)
    (h : J → F) (j : J) (hj : j ∈ t) (bad : ∀ i ∈ s, h j + 127 ≠ u i) :
    (∏ k ∈ t, (Polynomial.X-Polynomial.C (h k + 127))) ≠
      ∏ i ∈ s, (Polynomial.X-Polynomial.C (u i))^(m i) :=
  Multiplicities.outside s t u m (fun k => h k + 127) j hj bad

/--
id: F0917
from: [I0168, O0031, F0913]
keywords: [communication, channel bitmap, packed witness, Qwen3-0.6B]

Charge two visits to every active plane and the fixed directory
without using the number of tokens as a multiplier.
-/
theorem costs :
    (57*2*128 + 28*120*16 : ℕ) = 68352 ∧
    (2*16*(57*2+28*120) : ℕ) = 111168 ∧
    (255*4 : ℕ) = 1020 ∧
    (20*1024*1024*2 : ℕ) = 41943040 ∧ (32768*1024 : ℕ) < 2^28 := by decide

end Akita.ChannelSlots
