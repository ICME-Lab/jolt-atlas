import Akita.MirrorScore
import Akita.JointPacket

/-! I0709. The two divisors are fixed before the test.
All sampled operations can take place in a larger field. -/
namespace Akita.ScoreCast
open Finset RatioDirection RatioBracket TernaryRow CeilingEnergy
open RoundTie (P)
noncomputable section
variable {I : Type*} [Fintype I] {J : Type} [Fintype J]
variable (F : Type*) [Field F]

def scaled (x : J → ℤ) (b d : ℤ) (j : J) := (b:F)/d*(x j:F)
def target (R b d g : ℤ) := (b:F)/(d:F)^2*((g+b*R^2:ℤ):F)

/--
id: F5211
from: [I0684, I0705, I0709, F4755, F5205, F5206, E05050]
keywords: [two divisors, score conversion, field gain, common source]

Rescale any integer direction at trial b to the common reference X/d.
The gain is the scaled and shifted original score.
-/
theorem convert (x h : J → ℤ) (R b d : ℤ) :
    MirrorScore.gain (scaled F x 1 d) (scaled F h b d)=target F R b d (score x h R b) := by
  have eq : score x h R b+b*R^2=∑ j, h j*(2*x j-b*h j) := by
    unfold score num den RatioDirection.norm
    rw [show 2*(∑ j, x j*h j)-b*(R^2+∑ j, h j^2)+b*R^2 =
       2*(∑ j, x j*h j)-b*(∑ j, h j^2) by ring]
    rw [mul_sum,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  unfold target MirrorScore.gain scaled
  rw [eq,Int.cast_sum,mul_sum]
  refine sum_congr rfl fun j _ => ?_
  push_cast
  simp only [div_eq_mul_inv]
  ring

variable [CharP F P]

/--
id: F5212
from: [I0706, I0709, F5165, E05050]
keywords: [common characteristic, residue equality, extension field, integer targets]

Integer equalities in the base field are unchanged in the test field.
-/
theorem agree (a b : ℤ) : (a:F)=(b:F) ↔ (a:ZMod P)=(b:ZMod P) := by
  rw [← sub_eq_zero,← Int.cast_sub,CharP.intCast_eq_zero_iff F P,← sub_eq_zero,
    ← Int.cast_sub,CharP.intCast_eq_zero_iff (ZMod P) P]

/--
id: F5213
from: [I0706, I0709, F5212, E05050]
keywords: [nonzero divisor, small positive scale, modulus]

Every strictly positive scale below the characteristic remains nonzero.
-/
theorem nz (a : ℤ) (ha : 0<a) (hp : a<P) : (a:F)≠0 := by
  intro z
  have div := (CharP.intCast_eq_zero_iff F P a).mp z
  exact (not_lt_of_ge (Int.le_of_dvd ha div)) hp

/--
id: F5214
from: [I0705, I0706, I0709, F5211, F5212, F5213, E05050]
keywords: [scaled equality, score congruence, nonzero coefficient, paired trials]

Once both public scales are units, a gain test is exactly
the original score congruence at that trial.
-/
theorem trial (x h : J → ℤ) (R b d g : ℤ)
    (hb : (b:F)≠0) (hd : (d:F)≠0) :
    MirrorScore.gain (scaled F x 1 d) (scaled F h b d)=target F R b d g ↔
    (score x h R b:ZMod P)=(g:ZMod P) := by
  rw [convert]
  unfold target
  rw [mul_right_inj' (div_ne_zero hb (pow_ne_zero _ hd)),agree,Int.cast_add,
    Int.cast_add,add_left_inj]

def pooled (t : I → ℤ) (q : ℤ) := ((q+∑ i, (66847232-allowance (t i)):ℤ):F)

/--
id: F5215
from: [I0706, I0709, F5154, F5156, F5212, E05050]
keywords: [group energy, common offset, field conversion, centered charge]

The pooled target uses only the guard word value and known offsets.
-/
theorem group (t : I → ℤ) (h : I → Row) (q : ℤ) :
    (∑ i, MirrorScore.energy (fun j => (h i j:F)))=pooled F t q ↔
    ((∑ i, charge (t i) (h i):ℤ):ZMod P)=(q:ZMod P) := by
  have e : (∑ i, MirrorScore.energy (fun j => (h i j:F))) =
      ((∑ i, RatioDirection.norm (h i):ℤ):F) := by
    simp only [MirrorScore.energy,RatioDirection.norm,Int.cast_sum,Int.cast_pow]
  have hq : (∑ i, RatioDirection.norm (h i)) =
      (∑ i, charge (t i) (h i))+(∑ i, (66847232-allowance (t i))) := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => by unfold charge; ring
  rw [e,hq,pooled,agree,Int.cast_add,Int.cast_add,add_left_inj]

end
end Akita.ScoreCast
