import Akita.GateFold
import Akita.PairedLimbs
import Mathlib.Algebra.Group.ForwardDiff

/-! Separate the top coefficient of the first non-range gate message.
No integer bound in this file is used for a random field challenge. -/
namespace Akita.SmallGrid
open Polynomial Finset fwdDiff

variable {F : Type*} [Field F]

private def Top (p : F[X]) (d : ℕ) (v : F) := p.natDegree ≤ d ∧ p.coeff d = v
private theorem star {x y : F[X]} {a b : ℕ} {u v : F}
    (h : Top x a u) (g : Top y b v) : Top (x*y) (a+b) (u*v) :=
  ⟨natDegree_mul_le.trans (Nat.add_le_add h.1 g.1),
   (coeff_mul_add_eq_of_natDegree_le h.1 g.1).trans (by rw [h.2,g.2])⟩
private theorem dropLeft {x y : F[X]} {a : ℕ} {v : F}
    (h : x.natDegree < a) (g : Top y a v) : Top (x+y) a v :=
  ⟨(natDegree_add_le _ _).trans (max_le h.le g.1),
    by rw [coeff_add,coeff_eq_zero_of_natDegree_lt h,zero_add,g.2]⟩
private theorem dropRight {x y : F[X]} {a : ℕ} {v : F}
    (g : Top x a v) (h : y.natDegree < a) : Top (x-y) a v :=
  ⟨(natDegree_sub_le _ _).trans (max_le g.1 h.le),
    by rw [coeff_sub,coeff_eq_zero_of_natDegree_lt h,sub_zero,g.2]⟩

/--
id: F0416
from: [I0118, F0226]
keywords: [integer grid, gate sumcheck, Newton basis]

The fourth Newton basis polynomial has scaled leading term equal to the fourth power of the slope.
-/
theorem quartic (k : F[X]) (hk : k.natDegree ≤ 1) (unit : (24:F) ≠ 0) :
    let t := k*(k-C 1)*(k-C 2)*(k-C 3)*C ((24:F)⁻¹)
    t.natDegree ≤ 4 ∧ 24*t.coeff 4 = (k.coeff 1)^4 := by
  have p : Top k 1 (k.coeff 1) := ⟨hk,rfl⟩
  have q (z:F) : Top (k-C z) 1 (k.coeff 1) := dropRight p (by simp)
  have c (z:F) : Top (C z) 0 z := by simp [Top]
  have h := star (star (star (star p (q 1)) (q 2)) (q 3)) (c ((24:F)⁻¹))
  exact ⟨h.1,by rw [h.2];field_simp⟩

/--
id: F0417
from: [I0118, F0416, F0227]
keywords: [integer grid, gate sumcheck, leading coefficient]

Once the range penalties have been separated, only the down term can reach degree nine.
-/
theorem leading (s j u d z a f b rest t : F[X]) (k : F)
    (hs : s.natDegree ≤ 1) (hj : j.natDegree ≤ 1)
    (hu : u.natDegree ≤ 1) (hd : d.natDegree ≤ 1)
    (hz : z.natDegree ≤ 1) (ha : a.natDegree ≤ 5)
    (hf : f.natDegree ≤ 5) (hb : b.natDegree ≤ 1)
    (hr : rest.natDegree ≤ 8) (ht : t.natDegree ≤ 4)
    (htop : 24*t.coeff 4 = k^4) :
    let h := rest + d * (((1-s)*(a + t*(b+j*s))-f)*u-z)
    h.natDegree ≤ 9 ∧
      24*h.coeff 9 = -(s.coeff 1)^2*k^4*j.coeff 1*u.coeff 1*d.coeff 1 := by
  have p (x:F[X]) (hx : x.natDegree ≤ 1) : Top x 1 (x.coeff 1) := ⟨hx,rfl⟩
  have q : Top (1-s) 1 (-(s.coeff 1)) := by
    refine ⟨(natDegree_sub_le _ _).trans (max_le (by simp) hs), ?_⟩
    rw [coeff_sub, coeff_one, if_neg (by decide), zero_sub]
  have m := dropLeft (show a.natDegree < 4+(1+1) by omega)
    (star (show Top t 4 (t.coeff 4) from ⟨ht,rfl⟩)
      (dropLeft (show b.natDegree < 1+1 by omega) (star (p j hj) (p s hs))))
  have act := dropRight (star q m) (by omega : f.natDegree < 1+(4+(1+1)))
  have r := star (p d hd) (dropRight (star act (p u hu)) (by omega : z.natDegree < 8))
  have h := dropLeft (show rest.natDegree < 9 by omega) r
  refine ⟨h.1,?_⟩
  dsimp
  rw [h.2,← htop]
  ring

/--
id: F0418
from: [I0118, F0417]
keywords: [integer grid, gate sumcheck, zero slope]

Any zero input slope annihilates the scaled leading term before the field weighting.
-/
theorem skip (s k j u d : F) (h : s=0 ∨ k=0 ∨ j=0 ∨ u=0) :
    -s^2*k^4*j*u*d = 0 := by
  rcases h with rfl|rfl|rfl|rfl <;> simp

/--
id: F0419
from: [I0118, F0417]
keywords: [integer grid, gate sumcheck, ninth difference]

The scaled top coefficient determines the ninth difference even when the degree drops.
-/
theorem difference (p : F[X]) (h : p.natDegree ≤ 9) (x : F) :
    (fwdDiff 1)^[9] p.eval x = 15120 * (24 * p.coeff 9) := by
  rcases eq_or_lt_of_le h with e|e
  · have f := congrFun (Polynomial.fwdDiff_iter_degree_eq_factorial p) x
    rw [leadingCoeff, e] at f
    rw [f]
    norm_num [Pi.smul_apply, smul_eq_mul, Nat.factorial, Pi.ofNat_apply]
    ring
  · rw [Polynomial.fwdDiff_iter_eq_zero_of_degree_lt e, coeff_eq_zero_of_natDegree_lt e]
    simp

set_option maxHeartbeats 1000000 in
/--
id: F0420
from: [I0118, F0419]
keywords: [integer grid, gate sumcheck, sample recovery]

Advance the sample grid by one using nine consecutive values and the scaled leading term.
-/
theorem recover (p : F[X]) (h : p.natDegree ≤ 9) (x : F) :
    let y (i:ℕ) := p.eval (x+i)
    y 9 = 15120 * (24 * p.coeff 9) + y 0 - 9*y 1 + 36*y 2 - 84*y 3 +
      126*y 4 - 126*y 5 + 84*y 6 - 36*y 7 + 9*y 8 := by
  have d := difference p h x
  rw [fwdDiff_iter_eq_sum_shift] at d
  norm_num [sum_range_succ, Nat.choose, zsmul_eq_mul, nsmul_eq_mul] at d ⊢
  linear_combination d

def chart (k j : ℤ) :=
  let x := k*(k-1)/2
  let y := k*(k-1)*(k-2)/6
  let t := k*(k-1)*(k-2)*(k-3)/24
  let blend := fun p q => p + j*(q-p)
  let b := blend (k*4+x*3+y*25-t*52) (2+k*5+x*24-y*30+t*4050)
  let l := blend (k*4+x*3-y*7-t*4) (2+k*5-x*8+y*18-t*46)
  let d := blend (k*2-y*4+t*8) (1+k*2-x*2+t*3)
  let w := blend (1+k+x*21-y*55+t*89) (1+k*2+x*4+y*3-t*45)
  (b,l,d,w,t)

/--
id: F0421
from: [I0118]
keywords: [integer grid, gate sumcheck, 32-bit overflow]

A legal pair of keys sampled at nine exceeds the signed 32-bit base chart.
-/
theorem overflow : (chart 36 9).1 = 2168357376 ∧ (chart 36 9).1 > 2^31-1 := by decide

/--
id: F0422
from: [I0118, F0421]
keywords: [integer grid, gate sumcheck, extrapolation bound]

The centered integer grid has uniform extrapolation bounds for any bounded nonnegative endpoints.
-/
theorem interval (a b t m : ℤ) (ha : 0 ≤ a ∧ a ≤ m) (hb : 0 ≤ b ∧ b ≤ m)
    (ht : -3 ≤ t ∧ t ≤ 5) : -4*m ≤ a+t*(b-a) ∧ a+t*(b-a) ≤ 5*m := by
  obtain ⟨hl,hh⟩ := ht
  interval_cases t <;> omega

def fits (k j : ℤ) : Prop :=
  let (b,l,d,w,t) := chart k j
  |b| ≤ 100000000 ∧ |l| ≤ 1000000 ∧ |d| ≤ 130000 ∧ |w| ≤ 2800000 ∧ |t| ≤ 4845
instance (k j : ℤ) : Decidable (fits k j) := by unfold fits; simp only [chart]; infer_instance

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 4000 in
/--
id: F0423
from: [I0118, F0422]
keywords: [integer grid, gate sumcheck, chart values]

All chart outputs are small throughout the centered rectangle of possible keys.
-/
theorem chartBounds (k j : ℤ) (hk : -16 ≤ k ∧ k ≤ 20) (hj : -4 ≤ j ∧ j ≤ 5) :
    fits k j := by
  have h : ∀ a : Fin 37, ∀ b : Fin 10, fits (a.val-16 : ℤ) (b.val-4 : ℤ) := by decide
  specialize h ⟨(k+16).toNat, by omega⟩ ⟨(j+4).toNat, by omega⟩
  simp only at h
  convert h using 1 <;> omega

/--
id: F0424
from: [I0118, F0422]
keywords: [integer grid, gate sumcheck, exact division]

The three integer Newton quotients are exact also for negative keys.
-/
theorem divisibility (k : ℤ) (lo : -16 ≤ k) (hi : k ≤ 20) :
    2 ∣ k*(k-1) ∧ 6 ∣ k*(k-1)*(k-2) ∧ 24 ∣ k*(k-1)*(k-2)*(k-3) := by
  interval_cases k <;> decide

private theorem prodB {x a y b : ℤ} (hx : |x| ≤ a) (hy : |y| ≤ b) :
    |x*y| ≤ a*b := by
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg _).trans hx)
private theorem sumB {x a y b : ℤ} (hx : |x| ≤ a) (hy : |y| ≤ b) :
    |x+y| ≤ a+b := (abs_add_le _ _).trans (add_le_add hx hy)
private theorem subB {x a y b : ℤ} (hx : |x| ≤ a) (hy : |y| ≤ b) :
    |x-y| ≤ a+b := by simpa [sub_eq_add_neg] using sumB hx (show |-y| ≤ b by simpa)

/--
id: F0425
from: [I0118, F0423]
keywords: [integer grid, gate sumcheck, word size]

Bounding the remaining arithmetic allows a signed word for the gate, span and congruence, and a double word for the down product.
-/
theorem widths (s j t a b u l d w base r c v : ℤ)
    (hs : -4 ≤ s ∧ s ≤ 5) (hj : |j| ≤ 5) (ht : |t| ≤ 4845)
    (ha : |a| ≤ 315) (hb : |b| ≤ 315) (hu : |u| ≤ 4718592)
    (hl : |l| ≤ 1000000) (hd : |d| ≤ 130000) (hw : |w| ≤ 2800000)
    (hbase : |base| ≤ 100000000) (hr : |r| ≤ 72) (hc : |c| ≤ 2560) (hv : |v| ≤ 315) :
    let m := base + a + t*(64*b+j*s)
    let act := (1-s)*m-d
    let q := (1-s)*(l+a)-d
    |m| < 2^31 ∧ |(1-2*s)*m| < 2^31 ∧ |act| < 2^31 ∧
    |(1-t)*(a+b)-w| < 2^31 ∧ |q*v-r-16*c| < 2^31 ∧ |act*u-r| < 2^63 := by
  have e : |s| ≤ 5 := by rw [abs_le];omega
  have f : |1-s| ≤ 5 := by rw [abs_le];omega
  have g : |1-2*s| ≤ 9 := by rw [abs_le];omega
  have m := sumB (sumB hbase ha) (prodB ht (sumB (prodB (show |(64:ℤ)| ≤ 64 by decide) hb) (prodB hj e)))
  have p := subB (prodB f m) hd
  have q := subB (prodB f (sumB hl ha)) hd
  have y := subB (prodB (subB (show |(1:ℤ)| ≤ 1 by decide) ht) (sumB ha hb)) hw
  have z := subB (subB (prodB q hv) hr) (prodB (show |(16:ℤ)| ≤ 16 by decide) hc)
  exact ⟨lt_of_le_of_lt m (by decide), lt_of_le_of_lt (prodB g m) (by decide),
    lt_of_le_of_lt p (by decide), lt_of_le_of_lt y (by decide),
    lt_of_le_of_lt z (by decide), lt_of_le_of_lt (subB (prodB p hu) hr) (by decide)⟩

/--
id: F0426
from: [I0118, F0417]
keywords: [integer grid, gate sumcheck, evaluation at infinity]

The leading term fits a signed word before multiplication by the down coefficient.
-/
theorem infinityWidth (s k j u : ℤ)
    (hs : |s| ≤ 1) (hk : |k| ≤ 4) (hj : |j| ≤ 1) (hu : |u| ≤ 1048575) :
    |-(s^2)*k^4*j*u| < 2^31 := by
  rw [abs_mul,abs_mul,abs_mul,abs_neg,abs_pow,abs_pow]
  have a := pow_le_pow_left₀ (abs_nonneg s) hs 2
  have b := pow_le_pow_left₀ (abs_nonneg k) hk 4
  have p := mul_le_mul a b (by positivity) (by positivity)
  have q := mul_le_mul p hj (by positivity) (by positivity)
  exact lt_of_le_of_lt (mul_le_mul q hu (by positivity) (by positivity)) (by decide)

/--
id: F0427
from: [I0118, F0422]
keywords: [integer grid, gate sumcheck, radix eight]

Radix-eight reconstruction commutes with signed affine samples.
-/
theorem radix (a b c d t : ℤ) :
    8*(a+t*(b-a)) + (c+t*(d-c)) =
      (8*a+c) + t*((8*b+d)-(8*a+c)) := by ring

/--
id: F0428
from: [I0118, F0422, F0425]
keywords: [integer grid, gate sumcheck, octal endpoints]

Octal endpoint bounds imply the required widths after centering the gate inputs.
-/
theorem endpoints (t a b : ℤ) (h : -3 ≤ t ∧ t ≤ 5) :
    (0 ≤ a ∧ a ≤ 63 → 0 ≤ b ∧ b ≤ 63 → |a+t*(b-a)| ≤ 315) ∧
    (0 ≤ a ∧ a ≤ 1048575 → 0 ≤ b ∧ b ≤ 1048575 →
      |a+t*(b-a)-524288| ≤ 4718592 ∧ |b-a| ≤ 1048575) ∧
    (0 ≤ a ∧ a ≤ 15 → 0 ≤ b ∧ b ≤ 15 → |a+t*(b-a)-8| ≤ 72) ∧
    (0 ≤ a ∧ a ≤ 511 → 0 ≤ b ∧ b ≤ 511 → |a+t*(b-a)-64| ≤ 2560) := by
  refine ⟨?_,?_,?_,?_⟩ <;> intro ha hb <;> have p := interval _ _ _ _ ha hb h <;>
    simp only [abs_le] <;> omega

/--
id: F0429
from: [I0118, F0424]
keywords: [integer grid, gate sumcheck, field division]

An exact integer quotient maps to field division when its divisor stays nonzero.
-/
theorem castExact (a b : ℤ) (h : b ∣ a) (nz : (b:F) ≠ 0) :
    ((a/b:ℤ):F) = (a:F) / b := by
  apply (eq_div_iff nz).mpr
  rw [← Int.cast_mul, Int.ediv_mul_cancel h]

/--
id: F0430
from: [I0118, F0395, F0422, F0429]
keywords: [integer grid, gate sumcheck, cubic high bit]

The cubic high-bit polynomial agrees with exact integer division even off the four roots.
-/
theorem highGrid (q : ℤ) (l : -12 ≤ q) (u : q ≤ 15) (nz : (6:F) ≠ 0) :
    let n := q*(q-1)*(7-2*q)
    |n| ≤ 5000 ∧ ((n/6-1 : ℤ) : F) = PairedLimbs.high (q:F) := by
  have v : |q*(q-1)*(7-2*q)| ≤ 5000 ∧ 6 ∣ q*(q-1)*(7-2*q) := by
    interval_cases q <;> decide
  have a := castExact _ _ v.2 (show ((6:ℤ):F) ≠ 0 by norm_cast)
  refine ⟨v.1,?_⟩
  dsimp [PairedLimbs.high]
  rw [Int.cast_sub, a]
  push_cast
  rfl

end Akita.SmallGrid
