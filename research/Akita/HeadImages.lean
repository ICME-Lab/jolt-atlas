import Akita.DerivedCommitment
import Akita.Rotated
import Akita.ScoreBounds
import Akita.Residue

/-! I0305. A shape test and a sharp pre-gain energy envelope for
the 1024-coordinate Q10 decision problem. -/
namespace Akita.HeadImages
open Finset
variable {I J : Type*}

/--
id: F2143
from: [I0305, I0302, E02446]
keywords: [image size, width threshold, output channels, Module-SIS]

After charging the public matrix, the head width must first pay
for the field image, then pay for the matrix on the packed gaps.
-/
theorem crossover (b n m D r q : ℕ) :
    64*(r*D)*(m+q) < b*n*m ↔ 64*(r*D)*q < (b*n-64*(r*D))*m := by
  rw [Nat.sub_mul, mul_add]
  omega

/--
id: F2144
from: [I0305, F2143]
keywords: [low-bit weights, image size, output width obstruction]

The length of the transformed model alone rules out a saving at
small output widths even before considering the packed gaps.
-/
theorem narrow (b n m D r q : ℕ) (small : b*n ≤ 64*(r*D)) :
    b*n*m ≤ 64*(r*D)*(m+q) :=
  Nat.mul_le_mul small (Nat.le_add_right _ _)

/--
id: F2145
from: [I0305, I0111, I0303, F2126, E02440]
keywords: [aligned blocks, support count, image storage, signed digit]

Per input column, even perfect packing into blocks of length L
requires enough images for its nonzero support. Reordering cannot
avoid this counting condition for the separate block representation.
-/
theorem volume (s : Finset J) (nz images : J → ℕ) (L w : ℕ)
    (fill : ∀ j ∈ s, nz j ≤ L * images j) :
    w * (∑ j ∈ s, nz j) ≤ L * (w * ∑ j ∈ s, images j) := by
  rw [mul_left_comm L w]
  apply Nat.mul_le_mul_left
  rw [mul_sum]
  exact sum_le_sum fill

/--
id: F2146
from: [I0305, F2126, F2145]
keywords: [signed digit support, nonzero weight, linear decoder]

Every nonzero weight and every nonzero input scale need at least
one physical coefficient somewhere in that row of the expansion.
-/
theorem active [Fintype I] (a v : I → ℤ) (w q : ℤ)
    (ww : w ≠ 0) (qq : q ≠ 0) (eq : ∑ i, a i * v i = w*q) : ∃ i, v i ≠ 0 := by
  by_contra! all
  exact mul_ne_zero ww qq (by simpa [all] using eq.symm)

def Band (S h q : ℤ) : Prop :=
  (0 ≤ S ∧ S ≤ 2^56) ∧ (0 < h ∧ h^2 ≤ 4*S+4295 ∧ 4*S+4295 < (h+1)^2) ∧
  q = (2^31+h)/(2*h)

/--
id: F2147
from: [I0305, F0672, F0674, F1103]
keywords: [Q10, final RMSNorm, integer reciprocal, root band]

Use the residual scale four at width 1024. The same squared-root
ceiling occurs as with scale 32 at width 128.
-/
theorem band {S h q : ℤ} (ok : Band S h q) :
    65 ≤ h ∧ h ≤ 2^29 ∧ 2 ≤ q ∧ q ≤ 16519105 ∧ (2*q-1)*h ≤ 2^31 := by
  obtain ⟨⟨a,b⟩,⟨c,d,e⟩,z⟩ := ok
  have lo : 65 ≤ h := by
    by_contra! low
    nlinarith [pow_le_pow_left₀ (by omega : 0 ≤ h+1) (show h+1 ≤ 65 by omega) 2]
  have hi : h ≤ 2^29 := by
    by_contra! high
    nlinarith [pow_le_pow_left₀ (by norm_num : (0:ℤ) ≤ 2^29+1)
      (show 2^29+1 ≤ h by omega) 2]
  have pos : 0 < 2*h := by omega
  have x := (Int.le_ediv_iff_mul_le pos).mp z.le
  have y := (Int.ediv_lt_iff_lt_mul pos).mp (show (2^31+h)/(2*h) < q+1 by omega)
  refine ⟨lo,hi,?_,?_,by linarith⟩
  · by_contra! H
    nlinarith
  · by_contra! H
    nlinarith

abbrev top : ℤ := 415051742431549359

/--
id: F2148
from: [I0305, F1104, F1105, F2147, E02449]
keywords: [sharp energy, rounded reciprocal, integer norm, final normalization]

The scale three interval controls the maximum squared norm before
multiplication by the individual gains.
-/
theorem energy {S h q : ℤ} (ok : Band S h q) : S*q^2 ≤ top := by
  obtain ⟨lo,hi,small,large,limit⟩ := band ok
  have upper := ok.2.1.2.2
  unfold top
  by_cases h3 : q=3
  · subst q
    have m : h+1 ≤ 429496730 := by omega
    have u := pow_le_pow_left₀ (by omega : 0 ≤ h+1) m 2
    omega
  have cut : (h+1)*q ≤ 1250000000 := by
    by_cases h2 : q=2
    · subst q
      omega
    · have big : 4 ≤ q := by omega
      have e : 7*h ≤ 2^31 := by nlinarith
      linarith
  have sq := pow_le_pow_left₀ (by positivity : 0 ≤ (h+1)*q) cut 2
  nlinarith only [sq,mul_le_mul_of_nonneg_right upper.le (sq_nonneg q),sq_nonneg q]

/--
id: F2149
from: [I0305, F2148, E02449]
keywords: [sharpness, integer normalization, signed 24-bit residual, extremal scale]

The ten constant runs encode a signed input meeting the energy
ceiling. No claim is made that a sequence of tokens reaches this row.
-/
theorem attained :
    let x : ℤ := 6710886
    let S := 415*(x+1)^2+601*x^2+
      ((x-2590)^2+(x+2590)^2)+((x-46)^2+(x+46)^2)+
      ((x-3)^2+(x+3)^2)+((x-1)^2+(x+1)^2)
    415+601+8=1024 ∧ 0 ≤ x-2590 ∧ x+2590 < 2^23 ∧
      Band S 429496729 3 ∧ S*3^2 = top := by
  unfold Band top
  decide

/--
id: F2150
from: [I0305, F0348, F0351, F0674, F2147]
keywords: [signed input, per-coordinate cap, final gain, RMSNorm]

This separate bound applies before expanding the public input in
small signed digits.
-/
theorem coordinate {S h q : ℤ} (ok : Band S h q) (x g : ℤ)
    (hx : |x| ≤ 2^23) (sq : x^2 ≤ S) :
    |(x*q*g+2^23)/2^24| ≤ ((2^29+2^22)*|g|+2^23)/2^24 := by
  obtain ⟨_,_,lo,_,limit⟩ := band ok
  have b := (Residue.selfBound x S h q sq ok.1.2 ok.2.1.1 ok.2.1.2 ok.2.2).1
  apply Rotated.normWidth
  rw [abs_mul,abs_of_nonneg (show 0 ≤ q by omega)]
  nlinarith [mul_le_mul_of_nonneg_right b (show 0 ≤ 2*q-1 by omega)]

/--
id: F2151
from: [I0305, F0353, F0544, F2148]
keywords: [weighted score bound, gain-weighted row, integer division, final head]

For any row, including the difference of two vocabulary rows, use
Cauchy on the gain-weighted coefficients and then pay half a unit
of rounding error for each unit of absolute coefficient mass.
-/
theorem score [Fintype I] (w g x y : I → ℤ) (h q : ℤ)
    (ok : Band (∑ i, x i ^ 2) h q)
    (out : ∀ i, y i = (x i*q*g i+2^23)/2^24)
    (b : ℤ) (pos : 0 ≤ b)
    (sq : (∑ i, (w i*g i)^2) * top < (b+1)^2) :
    2^24*|∑ i, w i*y i| ≤ b + 2^23*∑ i, |w i| := by
  have mass : ∑ i, (x i*q)^2 ≤ top := by
    simp_rw [mul_pow]
    rw [← sum_mul]
    exact energy ok
  have absDot : ∑ i, |w i*g i| * |x i*q| ≤ b := by
    have cs := sum_mul_sq_le_sq_mul_sq univ (fun i => |w i*g i|) (fun i => |x i*q|)
    simp only [sq_abs] at cs
    have lt := cs.trans_lt ((mul_le_mul_of_nonneg_left mass
      (sum_nonneg fun _ _ => sq_nonneg _)).trans_lt sq)
    by_contra! bad
    exact (not_le_of_gt lt) (pow_le_pow_left₀ (by omega) (Int.add_one_le_of_lt bad) 2)
  calc
    _ ≤ ∑ i, 2^24*|w i*y i| := by
      rw [← mul_sum]
      exact mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by norm_num)
    _ ≤ ∑ i, (|w i*g i| * |x i*q| + 2^23*|w i|) := by
      refine sum_le_sum fun i _ => ?_
      have e : 2^24*|y i| ≤ |x i*q*g i|+2^23 := by
        rw [out, abs_eq_max_neg, abs_eq_max_neg]
        omega
      simp only [abs_mul] at *
      nlinarith only [mul_le_mul_of_nonneg_left e (abs_nonneg (w i))]
    _ ≤ _ := by rw [sum_add_distrib, ← mul_sum]; exact add_le_add absDot le_rfl

end Akita.HeadImages
