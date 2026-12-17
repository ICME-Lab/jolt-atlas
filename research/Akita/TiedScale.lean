import Akita.FinalRead
import Akita.WideDirection

/-! I0615. Separate the precision of the tied vocabulary from the
proof of an arbitrary auxiliary input. All dimensions are logical. -/
namespace Akita.TiedScale
open Finset SquaredRadius
open WideDirection (Z)
variable {n : ℕ}

/--
id: F4175
from: [I0615, F3802, F4091]
keywords: [tangent, final gain, RMSNorm, squared radius, arbitrary width]

Use the integer tangent before multiplying by the maximum gain.
The direction may include signed carries.
-/
theorem gained (h g : Vec n) (G H : ℤ)
    (pass : energy h - l1 h < n*(1024:ℤ)^2)
    (cap : (n:ℤ)*(2*1024^2+2*1024+1) ≤ 2*H^2+2)
    (coeff : ∀ i, |g i| ≤ G) :
    energy (fun i => g i*h i) ≤ (G*H)^2 := by
  have t := (tangent h 1024 (by decide) pass).2
  have b : energy h ≤ H^2 := by omega
  calc
    _ ≤ ∑ i, G^2 * (h i)^2 := by
      apply sum_le_sum
      intro i _
      rw [mul_pow]
      have a := pow_le_pow_left₀ (abs_nonneg _) (coeff i) 2
      rw [sq_abs] at a
      exact mul_le_mul_of_nonneg_right a (sq_nonneg _)
    _ = G^2 * energy h := by rw [← mul_sum]; rfl
    _ ≤ _ := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left b (sq_nonneg _)

/--
id: F4176
from: [I0615, F3766]
keywords: [Euclidean norm, triangle inequality, integer radius, arbitrary dimension]

The bound admits an arbitrary number of signed coordinates.
-/
theorem add (x y : Vec n) (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : energy x ≤ a^2) (hy : energy y ≤ b^2) :
    energy (fun i => x i + y i) ≤ (a+b)^2 := by
  have h : (∑ i, x i*y i)^2 ≤ energy x * energy y :=
    sum_mul_sq_le_sq_mul_sq univ x y
  have p : 0 ≤ energy y := sum_nonneg fun _ _ => sq_nonneg _
  have c : ∑ i, x i*y i ≤ a*b := by
    nlinarith only [h.trans (mul_le_mul hx hy p (sq_nonneg _)),mul_nonneg ha hb]
  have e : energy (fun i => x i + y i) = energy x + energy y + 2*∑ i, x i*y i := by
    unfold energy
    rw [mul_sum,←sum_add_distrib,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith only [e,c,hx,hy]

/--
id: F4177
from: [I0615, F3039, F3767, F4176]
keywords: [nearest rounding, coarse witness, arbitrary dimension, error norm]

Every step in the sufficient interval has an honest short witness.
The verifier may accept a different one if its measured errors pass.
-/
theorem witness (y : Vec n) (s M e : ℤ) (hs : 0 < s)
    (he : 0 ≤ e ∧ e ≤ M) (width : (n:ℤ) ≤ 4*e^2)
    (fit : energy y ≤ (s*(M-e))^2) :
    energy (SquaredRadius.round y s) ≤ M^2 ∧
      energy (err y (SquaredRadius.round y s) s) ≤ (s*e)^2 := by
  let q := SquaredRadius.round y s
  let d := err y q s
  have cell (i : Fin n) : 4*(d i)^2 ≤ s^2 := by
    have t := (RadiusCrossing.nearest (y i) s (q i) hs).mp rfl
    have u : |2*d i| ≤ s := by
      rw [abs_le]
      exact ⟨t.1,t.2.le⟩
    have eq := pow_le_pow_left₀ (abs_nonneg _) u 2
    rw [sq_abs,mul_pow] at eq
    exact eq
  have bound : energy d ≤ (s*e)^2 := by
    have t := sum_le_sum (s:=univ) fun i _ => cell i
    rw [← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at t
    have u := mul_le_mul_of_nonneg_right width (sq_nonneg s)
    unfold energy
    linarith only [t,u]
  refine ⟨?_,bound⟩
  have neg : energy (fun i => -d i) ≤ (s*e)^2 := by
    simpa only [energy,neg_sq] using bound
  have b := add y _ _ _ (mul_nonneg hs.le (sub_nonneg.mpr he.2)) (mul_nonneg hs.le he.1) fit neg
  have idn : energy (fun i => y i + -d i) = s^2*energy q := by
    unfold energy
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by dsimp only [d,err]; ring
  rw [idn] at b
  change energy q ≤ M^2
  apply le_of_mul_le_mul_left _ (show 0 < s^2 by positivity)
  linarith only [b]

/--
id: F4178
from: [I0615, F0058, F4100, F4170, F4176]
keywords: [positive lift, squared residual, full prime interval, signed auxiliary input]

A squared norm is nonnegative. Both candidates may use the whole
interval below the modulus. The coarse radius is recovered first.
-/
theorem recover (y c : Vec n) (A M N D s : ℤ) (width : n ≤ 2560)
    (short : ∀ i, |c i| ≤ 32768)
    (hA : 0 ≤ A) (hM : 0 ≤ M ∧ M ≤ 1024) (hs : 0 < s)
    (bound : energy y ≤ A^2) (fit : A+s*M ≤ 2^32-1)
    (hn : 0 ≤ N ∧ N ≤ M^2) (hd : 0 ≤ D ∧ D < RoundTie.P)
    (cn : (energy c : Z) = N) (cd : (energy (err y c s) : Z) = D) :
    energy c = N ∧ energy (err y c s) = D := by
  have top : N ≤ 2^32 := hn.2.trans
    ((pow_le_pow_left₀ hM.1 hM.2 2).trans (by decide))
  have norm := (WideDirection.norm c N width (fun i => (short i).trans (by decide))
    ⟨hn.1,top⟩ cn).1
  have u : energy (fun i => -(s*c i)) ≤ (s*M)^2 := by
    have lift : energy (fun i => -(s*c i)) = s^2*energy c := by
      simp only [energy,neg_sq,mul_pow,mul_sum]
    rw [lift,norm,mul_pow]
    exact mul_le_mul_of_nonneg_left hn.2 (sq_nonneg _)
  have upper := add y _ _ _ hA (mul_nonneg hs.le hM.1) bound u
  have topd : energy (err y c s) < RoundTie.P := by
    have H := pow_le_pow_left₀ (add_nonneg hA (mul_nonneg hs.le hM.1)) fit 2
    have h := (upper.trans H).trans_lt (by decide : ((2:ℤ)^32-1)^2 < RoundTie.P)
    simpa only [err,sub_eq_add_neg] using h
  have low : 0 ≤ energy (err y c s) := sum_nonneg fun _ _ => sq_nonneg _
  have div := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ RoundTie.P).mp cd
  exact ⟨norm,(sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs div (by omega))).symm⟩

/--
id: F4179
from: [I0615, F0544, F3804]
keywords: [dot product, integer Cauchy, tied vocabulary, euclidean radius]

A signed score can use either endpoint of this interval.
-/
theorem ball (w y : Vec n) (R A : ℤ) (hr : 0 ≤ R) (ha : 0 ≤ A)
    (hw : energy w ≤ R^2) (hy : energy y ≤ A^2) :
    |dot w y| ≤ R*A := by
  have h : dot w y ^ 2 ≤ energy w * energy y :=
    sum_mul_sq_le_sq_mul_sq univ w y
  have p : 0 ≤ energy y := sum_nonneg fun _ _ => sq_nonneg _
  have t := h.trans (mul_le_mul hw hy p (sq_nonneg _))
  rw [← mul_pow] at t
  simpa only [abs_of_nonneg (mul_nonneg hr ha)] using (sq_le_sq.mp t)

/--
id: F4180
from: [I0615, F3777, E04376]
keywords: [raw threshold, half up, signed byte, coarse comparison, displacement]

Use an exact last score a with rounding unit U. The bound accounts
for every outsider, including the next-smaller ID and any negative tie.
-/
theorem slack (a U s M R e r w b : ℤ)
    (hu : 0 < U) (hs : 0 < s) (hb : U ≤ b*s)
    (hr : 0 ≤ r ∧ r ≤ R) (he : 0 ≤ e)
    (leader : |a| ≤ (R*(M+e))*s) (candidate : |w| ≤ R*M) :
    |(PolicyPrefix.round U a*U-U/2-1)/s - e*r - w| ≤ 2*R*(M+e)+b := by
  let x := PolicyPrefix.round U a
  let t := x*U-U/2-1
  have cell := (PolicyPrefix.exactCell a U x hu).mp rfl
  have lo : a-U ≤ t := by unfold t; linarith only [cell.2]
  have hi : t < a := by unfold t; linarith only [cell.1]
  have small := abs_le.mp leader
  have up : t/s ≤ R*(M+e) := by
    have u : t/s < R*(M+e) := (Int.ediv_lt_iff_lt_mul hs).mpr (hi.trans_le small.2)
    exact u.le
  have down : -(R*(M+e)+b) ≤ t/s := by
    rw [Int.le_ediv_iff_mul_le hs]
    linarith only [hb,small.1,lo]
  have ep := mul_le_mul_of_nonneg_left hr.2 he
  have er := mul_nonneg he hr.1
  have re := mul_nonneg (hr.1.trans hr.2) he
  have bb : 0 ≤ b := nonneg_of_mul_nonneg_left (hu.le.trans hb) hs
  have c := abs_le.mp candidate
  change |t/s-e*r-w| ≤ _
  rw [abs_le]
  constructor <;> linarith only [up,down,ep,er,re,c.1,c.2,bb]

/--
id: F4181
from: [I0615, F3303, F4180]
keywords: [signed byte, implicit low word, Euclidean division, displacement]

A symmetric cap slightly below 2²³ suffices even when the slack
is negative. Only the high digit can have a negative sign.
-/
theorem digits (x : ℤ) (hx : |x| < 2^23) :
    -128 ≤ x/65536 ∧ x/65536 < 128 ∧
    0 ≤ x%65536 ∧ x%65536 < 65536 ∧ x%65536+(x/65536)*65536 = x := by
  rw [abs_lt] at hx
  omega

/--
id: F4182
from: [I0615, F4177, F4178, F4180, F4181, E04376]
keywords: [Qwen3-4B, Qwen3.5-0.8B, tied embedding, comparison radius, Q12]

For the three proposed embedding grids the largest allowed scale
admits an honest query under a common 2²⁹ gained radius. Every scale
retains the unsigned lift and the byte bound.
-/
theorem grids (R M B s : ℤ)
    (choice : (R=2048 ∧ M=1024 ∧ B=128) ∨ (R=4096 ∧ M=997 ∧ B=256) ∨
      (R=8192 ∧ M=485 ∧ B=512))
    (hs : 8192 ≤ s ∧ s ≤ 2^21) :
    2^29 ≤ 2^21*(M-26) ∧ 2^29+s*M ≤ 2^32-1 ∧
      2*R*(M+26)+B < 2^23 := by
  rcases choice with ⟨rfl,rfl,rfl⟩|⟨rfl,rfl,rfl⟩|⟨rfl,rfl,rfl⟩ <;> omega

/--
id: F4183
from: [I0615, F4179, F4180, F4181]
keywords: [uniform outsider, exact leader, tied radius, sparse byte]

Derive the displacement bound from vector hypotheses alone.
The two embedding rows can coincide.
-/
theorem cover (y c a w : Vec n) (U s M R e r b : ℤ)
    (hu : 0 < U) (hs : 0 < s) (hb : U ≤ b*s)
    (hr : 0 ≤ r ∧ r ≤ R) (he : 0 ≤ e) (hm : 0 ≤ M)
    (ha : energy a ≤ R^2) (hw : energy w ≤ R^2)
    (hy : energy y ≤ ((M+e)*s)^2) (hc : energy c ≤ M^2)
    (room : 2*R*(M+e)+b < 2^23) :
    let x := (PolicyPrefix.round U (dot a y)*U-U/2-1)/s-e*r-dot w c
    (-128 ≤ x/65536 ∧ x/65536 < 128 ∧
     0 ≤ x%65536 ∧ x%65536 < 65536 ∧ x%65536+(x/65536)*65536 = x) := by
  have r0 := hr.1.trans hr.2
  have leader := ball a y R _ r0 (mul_nonneg (add_nonneg hm he) hs.le) ha hy
  rw [← mul_assoc] at leader
  exact digits _ ((slack _ _ _ _ _ _ _ _ _ hu hs hb hr he leader
    (ball w c R M r0 hm hw hc)).trans_lt room)

end Akita.TiedScale
