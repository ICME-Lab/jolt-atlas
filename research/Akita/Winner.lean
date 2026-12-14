import Akita.Readback
import Akita.Residue

/-! I0150. Remove a known winner from a causal row, move both slacks
to a weighted lookup and recover the two QK roundings over the integers. -/
namespace Akita.Winner
open Finset Readback

variable {n : ℕ}

def swapKey (i p j : Fin n) := if j = p then i else if j = i then p else j

/--
id: F0698
from: [I0150]
keywords: [causal attention, involution, diagonal swap]

Exchanging a causal key with the diagonal preserves the prefix and is self-inverse.
-/
theorem causal (i p j : Fin n) (hp : p ≤ i) (hj : j ≤ i) :
    swapKey i p j ≤ i ∧ swapKey i p (swapKey i p j) = j := by
  by_cases a : j = p
  · subst j
    by_cases b : i = p <;> simp [swapKey,b]
  by_cases b : j = i
  · subst j
    simp [swapKey,a,hp]
  simp [swapKey,a,b,hj]

/--
id: F0699
from: [I0150, F0698]
keywords: [causal attention, selected key, diagonal swap]

The diagonal is exactly the preimage of the selected entry, also when the selection was already diagonal.
-/
theorem winner (i p j : Fin n) :
    swapKey i p j = p ↔ j = i := by
  by_cases a : i = p
  · subst p
    simp [swapKey]
  by_cases b : j = i
  · simp [b,swapKey,a]
  by_cases c : j = p
  · simp [c,swapKey,a,Ne.symm a]
  simp [swapKey,b,c]

section Rows
variable {R : Type*} [CommRing R]

/--
id: F0700
from: [I0150, F0698, F0699]
keywords: [causal attention, triangular packing, selected key, sum reindexing]

The transposed strict prefix plus the selected term recovers the whole row sum.
-/
theorem omitSelected (i p : Fin n) (hp : p ≤ i) (f : Fin n → R) :
    (∑ j, if j < i then f (swapKey i p j) else 0) + f p =
      ∑ j, if j ≤ i then f j else 0 := by
  have aux (j : Fin n) : (if j < i then f (swapKey i p j) else 0) +
      (if j = p then f p else 0) = (if j < i then f j else 0) +
      (if j = p then f i else 0) := by
    by_cases a : j = p
    · subst j
      rcases hp.eq_or_lt with rfl|lt
      · simp
      · simp [lt,swapKey,add_comm]
    by_cases b : j < i
    · simp [b,swapKey,a,b.ne]
    simp [a,b]
  have eq := sum_congr (s₁ := univ) (s₂ := univ) rfl (fun j _ => aux j)
  simp only [sum_add_distrib,sum_ite_eq',mem_univ,ite_true] at eq
  rw [eq, ← show (∑ j : Fin n, if j = i then f i else 0) = f i by simp,
    ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy j i with a|a|a
  · simp [a,a.le,a.ne]
  · simp [a]
  · simp [not_lt.mpr a.le,not_le.mpr a,a.ne']

/--
id: F0701
from: [I0150, F0700]
keywords: [causal attention, score gap, omitted diagonal]

The selected key has zero difference from itself, so its contribution can be omitted in a row gap sum.
-/
theorem zeroAtWinner (i p : Fin n) (hp : p ≤ i) (f : Fin n → R) (v : R) :
    (∑ j, if j < i then v * (f p - f (swapKey i p j)) else 0) =
      ∑ j, if j ≤ i then v * (f p - f j) else 0 := by
  simpa using omitSelected i p hp (fun j => v * (f p - f j))

/--
id: F0702
from: [I0150, F0690]
keywords: [triangular packing, adjoint read, diagonal swap]

Reading a swapped strict prefix at arbitrary coefficients adds one public coefficient times a difference.
-/
theorem highRow (i p : Fin n) (c f : Fin n → R) :
    (∑ j, if j < i then c j * f (swapKey i p j) else 0) =
      (∑ j, if j < i then c j * f j else 0) +
        (if p < i then c p * (f i - f p) else 0) := by
  have eq (j : Fin n) :
      (if j < i then c j * f (swapKey i p j) else 0) =
      (if j < i then c j * f j else 0) +
        (if j = p then (if p < i then c p * (f i - f p) else 0) else 0) := by
    by_cases a : j = p
    · subst j
      by_cases b : p < i <;> simp [swapKey,b]
      ring
    by_cases b : j < i
    · simp [swapKey,a,b,b.ne]
    simp [a,b]
  simp_rw [eq,sum_add_distrib]
  simp

/--
id: F0703
from: [I0150, F0693, F0702]
keywords: [adjoint read, repeated indices, scatter add]

The correction at the original key table is a pointwise term minus a scatter. Multiple rows can select the same column.
-/
theorem pullSwap (p : Fin n → Fin n) (w v : Fin n → R) :
    (∑ i, w i * (v i - v (p i))) = ∑ j, (w j - scatter w p j) * v j := by
  simp only [mul_sub,sub_mul,sum_sub_distrib,gather p w v]

variable {J D : Type*} [Fintype J] [Fintype D]

def lower (w : J → R) (v : J → D → R) (o : D → R) (c : D) :=
  2*(∑ j, w j * v j c) + (∑ j, w j) - 2*(∑ j, w j)*o c

def upper (w : J → R) (v : J → D → R) (o : D → R) (c : D) :=
  2*(∑ j, w j) - 1 - lower w v o c

/--
id: F0704
from: [I0150, F0660]
keywords: [weighted lookup, virtual rounding, attention denominator, grouped-query attention]

A normalized channel read of both rounding slacks is a single weighted sum of value and output differences with a constant adjustment.
-/
theorem slacks (w : J → R) (v : J → D → R) (o : D → R) (a b : R)
    (x : D → R) (unit : ∑ c, x c = 1) :
    (∑ c, x c * (a * lower w v o c + b * upper w v o c)) =
      (∑ j, w j * (2*(a-b)*(dot x (v j) - dot x o) + (a+b))) - b := by
  let g := fun j c => w j * (2*(a-b)*(v j c - o c) + (a+b))
  have cell (c : D) : a * lower w v o c + b * upper w v o c =
      (∑ j, g j c) - b := by
    have lin (j : J) : g j c =
        2*(a-b)*(w j*v j c) + (a+b-2*(a-b)*o c)*w j := by
      unfold g
      ring
    simp only [upper,lower,lin,sum_add_distrib,← mul_sum]
    ring
  simp_rw [cell,mul_sub,sum_sub_distrib]
  rw [← sum_mul,unit,one_mul]
  simp_rw [mul_sum]
  rw [sum_comm]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  calc
    _ = ∑ c, (w j*(2*(a-b))*(x c * v j c) - w j*(2*(a-b))*(x c * o c) +
                w j*(a+b)*x c) := by
      refine sum_congr rfl fun c _ => ?_
      unfold g
      ring
    _ = _ := by
      simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,unit,dot]
      ring

/--
id: F0705
from: [I0150, F0700, F0704]
keywords: [weighted lookup, attained maximum, omitted diagonal]

Restoring the omitted term in the weighted sum requires the known peak weight and the read at its selected key.
-/
theorem selectedWeight (i p : Fin n) (hp : p ≤ i) (e w : Fin n → R) (peak : R)
    (hit : e p = peak) :
    (∑ j, if j ≤ i then e j * w j else 0) =
      (∑ j, if j < i then e (swapKey i p j) * w (swapKey i p j) else 0) + peak*w p := by
  rw [← omitSelected i p hp (fun j => e j * w j),hit]

end Rows

/--
id: F0706
from: [I0150, F0332, F0674]
keywords: [RMSNorm, energy bound, QK normalization]

A bound on a 128-channel energy and the integer root inequalities yield the scale bound required by the virtual byte check.
-/
theorem scaled (x s h q : ℤ) (hx : x^2 ≤ s) (hs : s ≤ 2^53)
    (hp : 0 < h) (root : h^2 ≤ 32*s+4295 ∧ 32*s+4295 < (h+1)^2)
    (hq : q = (2^31+h)/(2*h)) : |x*q| ≤ 2^30 :=
  (Residue.selfBound x (8*s) h q (by nlinarith [sq_nonneg x])
    (by omega) hp (by constructor <;> omega) hq).2

/--
id: F0707
from: [I0150, F0058, F0334]
keywords: [RoPE, Q4 rounding, R16, modular wraparound]

Membership of the remainder multiplied by 4096 in the 16-bit table fixes the signed rotation result.
-/
theorem rotateKey (x y c s z u : ℤ)
    (hx : |x| ≤ 2^23) (hy : |y| ≤ 2^23) (hz : |z| ≤ 2^23)
    (hc : |c| ≤ 16) (hs : |s| ≤ 16) (hu : 0 ≤ u ∧ u < 65536)
    (eq : ((4096*(x*c+y*s+8-16*z) : ℤ) : ZMod RoundTie.P) = (u : ZMod RoundTie.P)) :
    z = (x*c+y*s+8)/16 := by
  have b : |x*c+y*s| ≤ 2^28 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    exact (add_le_add (mul_le_mul hx hc (abs_nonneg _) (by norm_num))
      (mul_le_mul hy hs (abs_nonneg _) (by norm_num))).trans (by norm_num)
  have v : |4096*(x*c+y*s+8-16*z)| ≤ 2^42 := by rw [abs_le] at b hz ⊢; omega
  have e := Parity.no_wrap v (by rw [abs_le]; omega) (by decide) eq
  omega

/--
id: F0708
from: [I0150, F0697, F0700]
keywords: [Qwen3-0.6B, paired rows, lookup degree, coefficient count]

Count quotient entries, leaves in one seven-layer product and signed coefficients for a 1024-position request.
-/
theorem counts :
    448 * (512 * 1024) = 234881024 ∧
    7 * (200 * 128 * 1024 + 8 * 1024^2) = 242221056 ∧
    28 * (120 * 128 * 1024 + 8 * 1024^2) = 675282944 := by norm_num

end Akita.Winner
