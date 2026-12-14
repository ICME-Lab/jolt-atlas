import Akita.Tagged
import Akita.Scaling
import Akita.RoundTie

/-! Conditions for replacing an already rounded Q,K pair of public
bridges by its causal score differences. The private Q,K computations
and their authentication are separate obligations. See I0109. -/

namespace Akita.ScoreBridge
open Finset

section Integer

def code (peak score : ℤ) := min ((peak-score) / 2^20) 4095

def rounded (s : ℕ → ℤ) (peak : ℤ) (lut v : ℕ → ℤ) (t : ℕ) :=
  let w := fun j => lut (code peak (s j)).toNat
  let d := ∑ j ∈ range t, w j
  (2 * (∑ j ∈ range t, w j * v j) + d) / (2*d)

/--
id: F0323
from: [I0082, I0109, F0186]
keywords: [attention, score gap, RoPE, shift invariance]

A single shift after RoPE preserves a maximizing index and every
integer lookup address. Both sums use only the causal prefix. -/
theorem shift (s : ℕ → ℤ) (h t : ℕ) (z : ℤ) (lut v : ℕ → ℤ)
    (valid : h < t) (best : ∀ i < t, s i ≤ s h) :
    (∃ k < t, ∀ i < t, s i - z ≤ s k - z) ∧
    (∀ i, code (s h-z) (s i-z) = code (s h) (s i)) ∧
    rounded (fun i => s i-z) (s h-z) lut v t = rounded s (s h) lut v t := by
  have eq (i : ℕ) : code (s h-z) (s i-z) = code (s h) (s i) := by
    unfold code
    rw [sub_sub_sub_cancel_right]
  exact ⟨⟨h,valid,fun i hi => by have hi' := best i hi; omega⟩,eq,
    by simp only [rounded,eq]⟩

/--
id: F0324
from: [I0109, F0160, F0323]
keywords: [attention, score gap, RoPE, premature rounding]

Shifting after a coordinate-wise rounding is essential. Shifting
before the rotation and then rounding can change a score difference. -/
theorem early :
    let round4 := fun x : ℤ => (x+8)/16
    round4 8 - round4 7 ≠ round4 (8-7) ∧
    code (2^20) 0 ≠ code 0 0 := by decide

/--
id: F0325
from: [I0078, I0109, F0159]
keywords: [attention, score gap, RoPE, 24-bit coordinates]

For 128 signed 24-bit coordinates on each side, a directed
difference fits exactly in seven bytes. The lower endpoint -2^23
is allowed while the upper endpoint 2^23 is excluded. -/
theorem fit (q k b : Fin 128 → ℤ)
    (bounds : ∀ i, |q i| ≤ 2^23 ∧ -2^23 ≤ k i ∧ k i < 2^23 ∧
       -2^23 ≤ b i ∧ b i < 2^23) :
    |∑ i, q i * (k i-b i)| < 2^54 := by
  refine (abs_sum_le_sum_abs _ _).trans_lt ?_
  calc
    _ ≤ ∑ _ : Fin 128, (2^23:ℤ) * (2^24-1) := by
      refine sum_le_sum fun i _ => ?_
      rw [abs_mul]
      have h := bounds i
      exact mul_le_mul h.1 (by rw [abs_le]; omega) (abs_nonneg _) (by norm_num)
    _ < 2^54 := by norm_num

/--
id: F0326
from: [I0098, I0109, F0281, F0325]
keywords: [attention, score gap, RoPE, communication crossover]

Counting only the disclosed numbers, before any proof overhead.
7 bytes per difference, 16 heads, and no number for the first key. -/
theorem crossover (t : ℕ) (ht : 0<t) :
    56*t*(t-1) < 6144*t ↔ t ≤ 110 := by
  rw [show 56*t*(t-1) = t*(56*(t-1)) by ring, Nat.mul_comm 6144,
    Nat.mul_lt_mul_left ht]
  omega

end Integer

section Contraction

variable {I J D R : Type*} [Fintype I] [Fintype J] [Fintype D] [CommRing R]

def dot (x y : D → R) := ∑ d, x d * y d

/--
id: F0327
from: [I0082, I0109, F0323]
keywords: [attention, score gap, RoPE, relative keys]

Only the first valid key is needed as reference, with no division. -/
theorem relative (q k b : D → R) :
    dot q k - dot q b = dot q (fun d => k d - b d) := by
  simp only [dot,mul_sub,sum_sub_distrib]

def scan (mask : I → J → R) (b : J → R) (k : J → D → R) (o : J) (i : I) (d : D) :=
  ∑ j, mask i j * b j * (k j d - k o d)

/--
id: F0328
from: [I0082, I0109, F0253, F0327]
keywords: [attention, score gap, RoPE, causal prefix sum]

For the causal mask this is one prefix sum per channel.
The algebra holds over the field and also over the integers. -/
theorem contract (mask : I → J → R) (a : I → R) (b : J → R)
    (q : I → D → R) (k : J → D → R) (o : J) :
    (∑ i, ∑ j, mask i j * a i * b j * (dot (q i) (k j) - dot (q i) (k o))) =
      ∑ i, ∑ d, a i * q i d * scan mask b k o i d := by
  simp only [relative]
  simp only [dot,scan,mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun d _ => sum_congr rfl fun j _ => by ring

def suffix (mask : I → J → R) (u : I → R) (b : J → R) (j : J) :=
  b j * ∑ i, u i * mask i j

/--
id: F0329
from: [I0109, F0253, F0328]
keywords: [attention, score gap, RoPE, adjoint read]

One query to the prefix table is a linear functional on the
original rotated key table. The reference key has a correction. -/
theorem adjoint [DecidableEq J] (mask : I → J → R) (u : I → R)
    (v : D → R) (b : J → R) (k : J → D → R) (o : J) :
    (∑ i, ∑ d, u i * v d * scan mask b k o i d) =
    ∑ j, (suffix mask u b j - if j = o then ∑ l, suffix mask u b l else 0)
      * dot v (k j) := by
  have fix : (∑ j, (if j = o then ∑ l, suffix mask u b l else 0) * dot v (k j)) =
      (∑ l, suffix mask u b l) * dot v (k o) := by simp [ite_mul]
  simp only [sub_mul,sum_sub_distrib]
  rw [fix,sum_mul,← sum_sub_distrib]
  simp only [← mul_sub]
  rw [← contract mask u b (fun _ => v) k o, sum_comm]
  refine sum_congr rfl fun j _ => ?_
  simp only [suffix,mul_sum,sum_mul]
  exact sum_congr rfl fun i _ => by ring

end Contraction

section Bad
open MvPolynomial Fintype
variable {F : Type*} [Field F] {m n : ℕ}

noncomputable def residual (e : Fin m → Fin n → F) : MvPolynomial (Fin (m+n)) F :=
  ∑ i, ∑ j, X (Fin.castAdd n i) * X (Fin.natAdd m j) * C (e i j)

/--
id: F0330
from: [I0081, I0107, I0109, F0173, F0175, F0328]
keywords: [attention, score gap, RoPE, shared key challenge]

Flatten layer, head and query into i. Key-position randomness is
shared even across these rows. Masked and reference cells have zero
error by construction. The bound requires a fixed nonzero error. -/
theorem risk [DecidableEq F] (e : Fin m → Fin n → F)
    (i : Fin m) (j : Fin n) (bad : e i j ≠ 0) (s : Finset F) :
    #{x ∈ piFinset (fun _ : Fin (m+n) => s) |
      ∑ a, ∑ b, x (Fin.castAdd n a) * x (Fin.natAdd m b) * e a b = 0} /
        (#s ^ (m+n) : ℚ≥0) ≤ (2:ℚ≥0) / #s := by
  have form (x : Fin (m+n) → F) : eval x (residual e) =
      ∑ a, ∑ b, x (Fin.castAdd n a) * x (Fin.natAdd m b) * e a b := by
    simp only [residual,map_sum,map_mul,eval_C,eval_X]
  have ne : residual e ≠ 0 := by
    intro z
    have h := form (Fin.append (fun a => if a = i then 1 else 0)
      (fun b => if b = j then 1 else 0))
    rw [z,map_zero] at h
    exact bad (by simpa [ite_mul,Fin.append_left,Fin.append_right] using h.symm)
  have deg : (residual e).totalDegree ≤ 2 := by
    refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun a _ => ?_)
    refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun b _ => ?_)
    refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C,add_zero]
    exact (totalDegree_mul _ _).trans (by simp)
  have h := schwartz_zippel_totalDegree ne s
  simp only [form] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr deg) (by positivity))

end Bad

section Norm
open RoundTie

/--
id: F0331
from: [I0079, I0109, F0160]
keywords: [attention, integer lift, quotient range counterexample]

Dropping the quotient range is unsound even with a plausible
integer sum of squares. Four copies of 1/2 have squared norm one.
The two possible public norms even have the same integer root. -/
theorem fractional :
    let y : ZMod P := 9223372036854775779
    2*y = 1 ∧ 1024*y = 512 ∧ 4*y^2 = 1 ∧ y ≠ 0 ∧
    ((0+512)/1024 : ℕ) = 0 ∧ 65^2 ≤ (4295:ℕ) ∧ 4295+32 < (66:ℕ)^2 := by
  decide

/--
id: F0332
from: [I0079, I0109, F0058, F0331]
keywords: [attention, integer lift, RMSNorm, sum of squares]

A public integer sum of squares suffices to recover the exact
normalization factor when it is linked to 128 bounded coordinates. -/
theorem squared (x : Fin 128 → ℤ) (u : ℤ)
    (small : ∀ i, |x i| ≤ 2^23) (boxU : 0 ≤ u ∧ u ≤ 2^53)
    (eq : ((∑ i, x i^2 : ℤ) : ZMod P) = (u : ZMod P)) :
    ∑ i, x i^2 = u := by
  refine Parity.no_wrap (M := 2^53) ?_ (by rw [abs_le]; omega) (by decide) eq
  rw [abs_of_nonneg (sum_nonneg fun i _ => sq_nonneg _)]
  calc
    _ ≤ ∑ _ : Fin 128, (2^23:ℤ)^2 := by
      exact sum_le_sum fun i _ => by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (small i) _
    _ = _ := by norm_num

/--
id: F0333
from: [I0109, F0058, F0160, F0332]
keywords: [attention, integer lift, RMSNorm, modular wraparound]

The numerator may exceed p/2, so bound its difference with
the claimed rounded result directly instead of using F0058 verbatim. -/
theorem normalize (x y g s r : ℤ)
    (hx : |x| ≤ 2^23) (hy : |y| ≤ 2^23) (hg : |g| ≤ 98816)
    (hs : 0 ≤ s ∧ s ≤ 16519105) (hr : 0 ≤ r ∧ r < 2^24)
    (eq : ((x*g*s : ℤ) : ZMod P) = ((2^24*y + r - 2^23 : ℤ) : ZMod P)) :
    y = (x*g*s + 2^23)/2^24 ∧ r = (x*g*s + 2^23)%2^24 := by
  have h : |x*g*s| ≤ (2:ℤ)^23*98816*16519105 := by
    rw [abs_mul,abs_mul,abs_of_nonneg hs.1]
    exact mul_le_mul (mul_le_mul hx hg (abs_nonneg _) (by norm_num)) hs.2 hs.1 (by norm_num)
  have hd := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp eq
  rw [abs_le] at h hy
  have w := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hd (by unfold P; omega)
  omega

/--
id: F0334
from: [I0109, F0058, F0333]
keywords: [attention, integer lift, RoPE, Q4 rounding]

The two Q4 coefficients are individually bounded by 16. Rounding
uses Euclidean division also for a negative rotated coordinate. -/
theorem rotation (x y c s z r : ℤ)
    (hx : |x| ≤ 2^23) (hy : |y| ≤ 2^23) (hz : |z| ≤ 2^23)
    (hc : |c| ≤ 16) (hs : |s| ≤ 16) (hr : 0 ≤ r ∧ r < 16)
    (eq : ((x*c+y*s : ℤ) : ZMod P) = ((16*z+r-8 : ℤ) : ZMod P)) :
    z = (x*c+y*s+8)/16 ∧ r = (x*c+y*s+8)%16 := by
  have h : |x*c+y*s| ≤ 2^28 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    have step := add_le_add (mul_le_mul hx hc (abs_nonneg _) (by norm_num))
      (mul_le_mul hy hs (abs_nonneg _) (by norm_num))
    exact step.trans (by norm_num)
  have w := Parity.no_wrap h (by rw [abs_le] at hz ⊢; omega) (by decide) eq
  omega

/--
id: F0335
from: [I0098, I0106, I0109, F0284, F0305, F0330]
keywords: [attention, integer lift, digit counts]

Cell counts for one concrete authenticated encoding. Other
encodings may use fewer cells. Even a single additional 2/q charge would exceed the
previous one-shot arithmetic allowance at 120 bits. -/
theorem budgets :
    (28*24*(26+27)*8:ℕ) = 284928 ∧
    (28*3072*(26+27)*(8+8+8+8+2)*3:ℕ) = 58125312*8 ∧
    (∀ t : ℕ, 26 ≤ t → t ≤ 27 →
      4*2^24 < 28*3072*t*34 ∧ 28*3072*t*34 ≤ 5*2^24) ∧
    ((255+2:ℚ)/18446744073709551557^2 > 1/2^120) := by
  refine ⟨by decide,by decide,by intros; omega,by norm_num⟩

/--
id: F0336
from: [I0109, F0326, F0332, F0333]
keywords: [attention, integer lift, RMSNorm, communication]

Charging one eight-byte squared sum for each of 16 Q heads and
8 K heads tightens the crossover. The bound on the public root
gives the uniform bound used in normalize. -/
theorem withNorm (t root : ℕ) (ht : 0<t) (hr : 65 ≤ root) :
    (56*t*(t-1) + 192*t < 6144*t ↔ t ≤ 107) ∧
    (2^31 + root)/(2*root) ≤ 16519105 := by
  constructor
  · rw [show 56*t*(t-1)+192*t = t*(56*(t-1)+192) by ring,
      Nat.mul_comm 6144,Nat.mul_lt_mul_left ht]
    omega
  · apply Nat.le_of_lt_succ
    rw [Nat.div_lt_iff_lt_mul (by omega)]
    omega

end Norm

end Akita.ScoreBridge
