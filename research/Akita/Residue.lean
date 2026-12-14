import Akita.Poles

/-! Integer implications of the residual state certificate, when its
field equations and its common table memberships have been established.
The single challenge estimate does not cover the rest of the proof. -/
namespace Akita.Residue
open Finset

def value (l h : ℤ) := l - 32768 + 65536*h

/--
id: F0669
from: [I0147, F0658, O0005]
keywords: [residual stream, high correction, signed offset]

The checked offset code and the high correction certify a signed 24-bit state.
-/
theorem signed (l h : ℤ) (low : 0 ≤ l ∧ l < 65536) (high : |h| ≤ 127) :
    -(2^23) ≤ value l h ∧ value l h < 2^23 := by
  unfold value
  rw [abs_le] at high
  omega

/--
id: F0670
from: [I0147, O0005, F0669]
keywords: [residual stream, high correction, adjacent states]

Bounding the change of the public high part suffices even when the low parts change sign.
-/
theorem delta (a b h k : ℤ) (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (diff : |k-h| ≤ 127) :
    |value b k - value a h| ≤ 8388607 := by
  unfold value
  rw [abs_le] at *
  omega

/--
id: F0671
from: [I0147, F0670]
keywords: [residual stream, high correction, 128 counterexample]

A difference of 128 is unsafe for independent lows even with small absolute high parts.
-/
theorem sharp :
    |value 65535 128 - value 0 0| > 8388607 ∧
    |value 65535 64 - value 0 (-64)| > 8388607 ∧
    |value 65535 63 - value 0 (-64)| = 8388607 := by decide

def energy (x : Fin 1024 → ℤ) : ℤ := ∑ i, (x i)^2

/--
id: F0672
from: [I0146, I0147, F0669]
keywords: [residual stream, RMSNorm, sum of squares, coordinate bound]

One squared coordinate is no larger than the row energy, which fits in the base field.
-/
theorem energyBound (x : Fin 1024 → ℤ) (cap : ∀ i, |x i| ≤ 2^23) (i : Fin 1024) :
    x i ^ 2 ≤ energy x ∧ energy x ≤ 2^56 := by
  unfold energy
  constructor
  · exact single_le_sum (f := fun j => (x j)^2) (fun j _ => sq_nonneg _) (mem_univ i)
  calc
    _ ≤ ∑ _ : Fin 1024, (2^23 : ℤ)^2 := by
      apply sum_le_sum
      intro j _
      rw [← sq_abs (x j)]
      exact pow_le_pow_left₀ (abs_nonneg _) (cap j) _
    _ = _ := by norm_num

/--
id: F0673
from: [I0146, F0058, F0672]
keywords: [residual stream, RMSNorm, sum of squares, modular wraparound]

A correctly bounded row energy checked modulo the prime is the true integer energy.
-/
theorem liftS (x : Fin 1024 → ℤ) (cap : ∀ i, |x i| ≤ 2^23)
    (s : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^56)
    (eq : (energy x : ZMod RoundTie.P) = (s : ZMod RoundTie.P)) :
    energy x = s := by
  obtain ⟨lo,hi⟩ := energyBound x cap 0
  exact Parity.no_wrap (abs_le.mpr ⟨le_trans (by norm_num) ((sq_nonneg _).trans lo), hi⟩)
    (by rw [abs_le]; omega) (by decide) eq

/--
id: F0674
from: [I0146, F0672]
keywords: [residual stream, RMSNorm, sum of squares, integer square root, magnitude bound]

The integer root dominates twice each coordinate, limiting the scaled coordinate independently of the row.
-/
theorem selfBound (x s h q : ℤ) (hx : x^2 ≤ s) (hs : s ≤ 2^56)
    (hp : 0 < h) (root : h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2)
    (hq : q = (2^31+h)/(2*h)) : 2*|x| ≤ h ∧ |x*q| ≤ 2^30 := by
  have small : h ≤ 2^30 := by
    by_contra! H
    nlinarith [sq_nonneg (h-2^30),root.1]
  have b : 2*|x| ≤ h := by
    by_contra! H
    have bad : (h+1)^2 ≤ (2*|x|)^2 := pow_le_pow_left₀ (by omega) (by omega) 2
    rw [mul_pow, sq_abs] at bad
    linarith [root.2]
  have hn : 0 < 2*h := by omega
  have qge : 0 ≤ q := by rw [hq]; exact Int.ediv_nonneg (by omega) hn.le
  have qle : q*(2*h) ≤ 2^31+h := (Int.le_ediv_iff_mul_le hn).mp hq.le
  refine ⟨b,?_⟩
  rw [abs_mul, abs_of_nonneg qge]
  nlinarith [mul_le_mul_of_nonneg_right b qge]

def raw (x g q : ℤ) := x*q*g + 2^23

def virtualByte (x g q y a : ℤ) := 256 * (raw x g q - 2^24*y - 256*a)

/--
id: F0675
from: [I0146, F0674]
keywords: [residual stream, RMSNorm, sum of squares, scaled remainder]

The scaled low remainder cannot wrap at the registered gain bound.
-/
theorem byteBound (x g q y a : ℤ) (scaled : |x*q| ≤ 2^30) (gain : |g| ≤ 2^18)
    (out : |y| ≤ 2^23) (hi : 0 ≤ a ∧ a < 65536) :
    |virtualByte x g q y a| ≤ 2^58 := by
  have hg : |x*q*g| ≤ 2^30*2^18 := by
    rw [abs_mul]
    exact mul_le_mul scaled gain (abs_nonneg _) (by decide)
  unfold virtualByte raw
  rw [abs_le] at hg out ⊢
  omega

/--
id: F0676
from: [I0146, F0058, F0675]
keywords: [residual stream, RMSNorm, sum of squares, virtual byte lookup]

The single table check on the scaled virtual low byte recovers both the exact rounding and the two remainder parts.
-/
theorem round (x g q y a v : ℤ) (scaled : |x*q| ≤ 2^30) (gain : |g| ≤ 2^18)
    (out : |y| ≤ 2^23) (hi : 0 ≤ a ∧ a < 65536) (lo : 0 ≤ v ∧ v < 65536)
    (eq : (virtualByte x g q y a : ZMod RoundTie.P) = (v : ZMod RoundTie.P)) :
    y = raw x g q / 2^24 ∧ a = raw x g q % 2^24 / 256 ∧ v = 256 * (raw x g q % 256) := by
  have h := Parity.no_wrap (byteBound x g q y a scaled gain out hi)
    (by rw [abs_le]; omega) (by decide) eq
  unfold virtualByte at h
  omega

/--
id: F0677
from: [I0146, F0676]
keywords: [residual stream, RMSNorm, sum of squares, Euclidean division]

Honest Euclidean division produces two table entries, including for negative inputs.
-/
theorem honest (x g q : ℤ) :
    let t := raw x g q
    let a := t % 2^24 / 256
    let v := virtualByte x g q (t / 2^24) a
    (0 ≤ a ∧ a < 65536) ∧ (0 ≤ v ∧ v < 65536) := by
  dsimp only [virtualByte]
  omega

/--
id: F0678
from: [I0147, F0672, F0673, F0674, F0676]
keywords: [residual stream, RMSNorm, sum of squares, signed rounding]

Row energy and checked virtual residues imply the original signed normalization at any coordinate.
-/
theorem grid (x : Fin 1024 → ℤ) (cap : ∀ i, |x i| ≤ 2^23)
    (s h q : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^56)
    (eqS : (energy x : ZMod RoundTie.P) = (s : ZMod RoundTie.P))
    (hp : 0 < h) (rt : h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2)
    (hq : q = (2^31+h)/(2*h))
    (i : Fin 1024) (g y a v : ℤ) (gain : |g| ≤ 2^18)
    (out : |y| ≤ 2^23) (hi : 0 ≤ a ∧ a < 65536) (lo : 0 ≤ v ∧ v < 65536)
    (eq : (virtualByte (x i) g q y a : ZMod RoundTie.P) = (v : ZMod RoundTie.P)) :
    y = (x i*q*g + 2^23)/2^24 := by
  have b := (energyBound x cap i).1.trans_eq (liftS x cap s hs eqS)
  exact (round (x i) g q y a v (selfBound _ _ _ _ b hs.2 hp rt hq).2 gain out hi lo eq).1

section Polys
open Polynomial
variable {K J : Type*} [Field K] [Fintype J]
noncomputable def prodX (a : J → K) := ∏ j, (X - C (a j))

/--
id: F0679
from: [I0147]
keywords: [residual stream, product fingerprint, shifted product]

The fingerprint evaluates to the product of the shifted entries.
-/
theorem prodEval (a : J → K) (z : K) :
    (prodX a).eval z = ∏ j, (z-a j) := by simp [prodX,eval_prod]

/--
id: F0680
from: [I0147]
keywords: [residual stream, product fingerprint, degree bound]

The number of lookup slots bounds the degree, also for repeated values.
-/
theorem prodDegree (a : J → K) : (prodX a).natDegree ≤ Fintype.card J := by
  unfold prodX
  apply (natDegree_prod_le _ _).trans
  simp

/--
id: F0681
from: [I0147, F0679]
keywords: [residual stream, product fingerprint, out-of-table value]

An out-of-table entry separates two fixed product polynomials by evaluation at that entry.
-/
theorem outsider (a b : J → K) (i : J) (outside : ∀ j, a i ≠ b j) :
    prodX a - prodX b ≠ 0 := by
  intro eq
  have h := congrArg (fun p : K[X] => p.eval (a i)) (sub_eq_zero.mp eq)
  dsimp only at h
  rw [prodEval,prodEval,prod_eq_zero (mem_univ i) (sub_self _)] at h
  exact prod_ne_zero_iff.mpr (fun j _ => sub_ne_zero.mpr (outside j)) h.symm

/--
id: F0682
from: [I0147, F0680, F0681]
keywords: [residual stream, product fingerprint, soundness error]

A fixed table list admits at most as many bad product challenges as lookup slots.
-/
theorem roots [DecidableEq K] (a b : J → K) (i : J) (outside : ∀ j, a i ≠ b j)
    (accept : Finset K) (ok : ∀ z ∈ accept, ∏ j, (z-a j) = ∏ j, (z-b j)) :
    accept.card ≤ Fintype.card J := by
  have nz := outsider a b i outside
  refine (card_le_card (t := (prodX a - prodX b).roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le _ _).trans (max_le (prodDegree a) (prodDegree b)))))
  intro z hz
  apply Multiset.mem_toFinset.mpr
  apply (mem_roots nz).mpr
  change (prodX a - prodX b).eval z = 0
  rw [eval_sub,prodEval,prodEval,ok z hz,sub_self]

/--
id: F0683
from: [I0146, I0147]
keywords: [residual stream, joint opening, linear projection]

A common linear projection reads both residual updates from differences of consecutive states.
-/
theorem project (a : J → K) (x y : J → K) :
    ∑ i, a i * (y i - x i) = (∑ i, a i*y i) - ∑ i, a i*x i := by
  simp_rw [mul_sub, sum_sub_distrib]

/--
id: F0684
from: [I0147]
keywords: [residual stream, joint opening, interpolation error]

The interpolation error of two reported children is a line whose coefficients determine both errors.
-/
theorem pairClaim (left right p q z : K) :
    (1-z)*left + z*right - ((1-z)*p + z*q) =
      left-p + z*((right-q)-(left-p)) := by ring

/--
id: F0685
from: [I0147]
keywords: [residual stream, joint opening, RMSNorm, gain separation]

The gain and row scale remain separated in a linear read of the virtual byte.
-/
theorem separate {T D : Type*} [Fintype T] [Fintype D]
    (a s : T → K) (b g : D → K) (x : T → D → K) :
    ∑ t, ∑ c, a t * b c * (x t c * s t * g c) =
      ∑ t, ∑ c, (a t*s t)*(b c*g c)*x t c := by
  apply sum_congr rfl
  intro t _
  apply sum_congr rfl
  intro c _
  ring

end Polys

/--
id: F0686
from: [I0147, F0682]
keywords: [residual stream, joint opening, error budget]

The longest supported shape gives just over one hundred bits for the product collision term alone.
-/
theorem numbers :
    57*4*1024*1024 = 239075328 ∧ 57*3*1024*1024*2 = 358612992 ∧
    (239075328:ℚ)/(18446744073709551557^2) < 1/2^100 ∧
    1/(2:ℚ)^101 < 239075328/(18446744073709551557^2) := by norm_num

end Akita.Residue
