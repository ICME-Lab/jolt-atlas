import Akita.WindowEnvelope
import Akita.PhaseGram

/-! I0425. Balance Q/K gains and bound every unmasked attention score. -/
namespace Akita.HeadBudget
open Finset Readback
noncomputable section

/--
id: F2874
from: [I0425, F1118, E02943]
keywords: [rotary embedding, reciprocal scale, QK normalization, change of units]

One common nonzero factor on a query pair and its reciprocal on the key
cancel even at different angles. A second shared scale appears squared.
-/
theorem pair (x y z w c s d t r l : ℝ) (nz : l ≠ 0) :
    (c*(r*l*x)-s*(r*l*y))*(d*(r*z/l)-t*(r*w/l))+
    (s*(r*l*x)+c*(r*l*y))*(t*(r*z/l)+d*(r*w/l)) =
    r^2*((c*x-s*y)*(d*z-t*w)+(s*x+c*y)*(t*z+d*w)) := by
  field_simp

/--
id: F2875
from: [I0425, F2874]
keywords: [minimax, gain, reciprocal scale, equalization, box]

Equal positive side caps minimize the larger one among all reciprocal factors.
-/
theorem minimax (A B l u : ℝ) (p : 0 < A) (q : 0 < B) (both : 0 < l ∧ 0 < u)
    (eq : A*l=B/l) : max (A*l) (B/l) ≤ max (A*u) (B/u) := by
  rw [eq,max_self]
  rcases le_total l u with a|a
  · exact le_max_of_le_left (by rw [← eq]; gcongr)
  · exact le_max_of_le_right (by have := both.2; gcongr)

/--
id: F2876
from: [I0425, F2874, E02943]
keywords: [rounding budget, reciprocal scale, pair balance, minimum]

For positive terms the sum of the two first-order costs is also minimized at equality.
-/
theorem balance (A B l u : ℝ) (p : 0 < A) (hl : 0 < l) (hu : 0 < u)
    (eq : A*l=B/l) : A*l+B/l ≤ A*u+B/u := by
  have b : B=A*l*l := ((eq_div_iff hl.ne').mp eq).symm
  rw [← eq,b]
  rw [add_comm (A*u),← sub_le_iff_le_add,le_div_iff₀ hu]
  nlinarith only [mul_nonneg p.le (sq_nonneg (l-u))]

/--
id: F2877
from: [I0425, F1110]
keywords: [sine, cosine, phase, Euclidean norm, integer rounding]

A unit rotation scaled by 256 fits the phase radius 257 after two half-unit perturbations.
-/
theorem phase (x y c s : ℝ) (unit : x^2+y^2=256^2) (a : |x-c| ≤ 1/2)
    (b : |y-s| ≤ 1/2) : c^2+s^2 ≤ 257^2 := by
  have small : (x-c)^2+(y-s)^2 ≤ 1 := by
    have ca := pow_le_pow_left₀ (abs_nonneg _) a 2
    have cb := pow_le_pow_left₀ (abs_nonneg _) b 2
    rw [sq_abs] at ca cb
    linarith
  have l : 0 ≤ (x-256*(c-x))^2+(y-256*(s-y))^2 :=
    add_nonneg (sq_nonneg _) (sq_nonneg _)
  linarith only [unit,small,l]

/--
id: F2878
from: [I0425, F1110, F2877]
keywords: [pair energy, unequal gains, spectral bound, partial rotation]

Bound a pair before division. Use c=256 and s=0 for unrotated pairs.
-/
theorem block (x y g h c s G P : ℝ) (a : |g| ≤ G) (b : |h| ≤ G)
    (ph : c^2+s^2 ≤ P^2) :
    (c*(g*x)-s*(h*y))^2+(s*(g*x)+c*(h*y))^2 ≤ (G*P)^2*(x^2+y^2) := by
  have ga := pow_le_pow_left₀ (abs_nonneg _) a 2
  have gb := pow_le_pow_left₀ (abs_nonneg _) b 2
  rw [sq_abs] at ga gb
  have k : (g*x)^2+(h*y)^2 ≤ G^2*(x^2+y^2) := by
    rw [mul_pow,mul_pow,mul_add]
    exact add_le_add (mul_le_mul_of_nonneg_right ga (sq_nonneg _))
      (mul_le_mul_of_nonneg_right gb (sq_nonneg _))
  have m := mul_le_mul k ph (by positivity) (by positivity)
  linarith only [m]

variable {I : Type*} [Fintype I]

/--
id: F2879
from: [I0425, F2878]
keywords: [head energy, rotary blocks, normalization gains, common numerator]

Any pairing of the untouched coordinates gives the same head budget.
-/
theorem head (x y g h c s : I → ℝ) (G P : ℝ) (a : ∀ i, |g i| ≤ G)
    (b : ∀ i, |h i| ≤ G) (ph : ∀ i, (c i)^2+(s i)^2 ≤ P^2) :
    (∑ i, ((c i*(g i*x i)-s i*(h i*y i))^2+(s i*(g i*x i)+c i*(h i*y i))^2)) ≤
      (G*P)^2 * ∑ i, ((x i)^2+(y i)^2) := by
  rw [mul_sum]
  exact sum_le_sum fun i _ => block _ _ _ _ _ _ _ _ (a i) (b i) (ph i)

/--
id: F2880
from: [I0425, F1104, F2811]
keywords: [integer root, RMSNorm, head width, envelope]

The same division-free energy inequality works for both 128- and 256-channel heads.
-/
theorem root (m S h : ℝ) (floorRoot : m*S+4295 < (h+1)^2) :
    4294*m*S ≤ 4295*h^2 := by
  nlinarith [sq_nonneg (h-4294)]

/--
id: F2881
from: [I0425, F2879, F2880, F2753]
keywords: [integer grid, pre-round radius, RMSNorm, direct division, shaped divisor]

A single integer comparison certifies a radius before output rounding.
Increasing the common positive divisor cannot worsen this bound.
-/
theorem radius (m S h D u C R E : ℝ) (pm : 0 < m) (d : h*u ≤ D) (nonneg : 0 ≤ h*u)
    (floorRoot : m*S+4295 < (h+1)^2) (energy : E ≤ C^2*S)
    (check : 4295*C^2 ≤ 4294*m*(u*R)^2) : E ≤ (D*R)^2 := by
  have w := root _ _ _ floorRoot
  have a := mul_le_mul_of_nonneg_left energy (show 0 ≤ 4294*m by positivity)
  have b := mul_le_mul_of_nonneg_left w (sq_nonneg C)
  have c := mul_le_mul_of_nonneg_right check (sq_nonneg h)
  have e := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ nonneg d 2) (sq_nonneg R)
  apply (mul_le_mul_iff_right₀ (show 0 < 4294*m by positivity)).mp
  linarith only [a,b,c,mul_le_mul_of_nonneg_left e (show 0 ≤ 4294*m by positivity)]

/--
id: F2882
from: [I0425, F2881, F2863]
keywords: [rotation, RMSNorm, norm radius, common denominator]

Pass from a bound on the sum of squared integer numerators to the ideal vector.
-/
theorem ideal (w : I → ℝ) (D R : ℝ) (hd : 0 < D)
    (h : DeltaEnergy.sq w ≤ (D*R)^2) :
    DeltaEnergy.sq (DeltaEnergy.scale D⁻¹ w) ≤ R^2 := by
  rw [WindowEnvelope.scaled]
  apply (mul_le_mul_of_nonneg_left h (sq_nonneg _)).trans_eq
  rw [← mul_pow,inv_mul_cancel_left₀ hd.ne']

/--
id: F2883
from: [I0425, F2882]
keywords: [component bound, rounding, signed code, universal cap]

The ideal norm also controls every coordinate of the rounded output.
-/
theorem coordinate (x y : I → ℝ) (R : ℝ) (i : I) (hr : 0 ≤ R)
    (h : DeltaEnergy.sq x ≤ R^2) (e : |x i-y i| ≤ 1/2) :
    |y i| ≤ R+1/2 := by
  have u : (x i)^2 ≤ DeltaEnergy.sq x :=
    single_le_sum (f:=fun j => (x j)^2) (fun _ _ => sq_nonneg _) (mem_univ _)
  have v : |x i| ≤ R := by nlinarith [sq_abs (x i)]
  rw [abs_le] at v e ⊢
  constructor <;> linarith

/--
id: F2884
from: [I0425, F2694, F2882]
keywords: [head width, coordinate rounding, Euclidean norm, vector radius]

At width 256 add eight to the ideal radius and at width 128 six suffices.
-/
theorem rounded (x y : I → ℝ) (R e : ℝ) (hr : 0 ≤ R) (he : 0 ≤ e)
    (len : (Fintype.card I:ℝ) ≤ 4*e^2) (h : DeltaEnergy.sq x ≤ R^2)
    (err : ∀ i, |x i-y i| ≤ 1/2) :
    DeltaEnergy.sq y ≤ (R+e)^2 := by
  have each (i : I) : (x i-y i)^2 ≤ 1/4 := by
    have a := pow_le_pow_left₀ (abs_nonneg _) (err i) 2
    rw [sq_abs] at a
    linarith
  have v : DeltaEnergy.sq (x-y) ≤ e^2 := by
    apply (sum_le_sum (s:=univ) (fun i _ => each i)).trans
    rw [sum_const,nsmul_eq_mul,card_univ]
    linarith
  simpa using DeltaForgetting.triangle _ _ _ _ hr he h v

/--
id: F2885
from: [I0425, F1114, F2884]
keywords: [inner product, attention score, Cauchy bound]

A query and key obey their separate radius budgets.
-/
theorem score (x y : I → ℝ) (R T : ℝ) (hr : 0 ≤ R) (ht : 0 ≤ T)
    (hx : DeltaEnergy.sq x ≤ R^2) (hy : DeltaEnergy.sq y ≤ T^2) :
    |dot x y| ≤ R*T := by
  have cs : (dot x y)^2 ≤ DeltaEnergy.sq x * DeltaEnergy.sq y :=
    sum_mul_sq_le_sq_mul_sq univ x y
  have sq := cs.trans (mul_le_mul hx hy (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))
  rw [← mul_pow] at sq
  nlinarith only [sq,sq_abs (dot x y),mul_nonneg hr ht]

/--
id: F2886
from: [I0425, F1116, F2309, F2885]
keywords: [attention gap, direct lookup, partial rotation, signed score]

The same query can use any two visible keys. No distribution hypothesis enters.
-/
theorem gap (x y z : I → ℝ) (R T : ℝ) (hr : 0 ≤ R) (ht : 0 ≤ T)
    (hx : DeltaEnergy.sq x ≤ R^2) (hy : DeltaEnergy.sq y ≤ T^2)
    (hz : DeltaEnergy.sq z ≤ T^2) (high : dot x z ≤ dot x y) (lim : 2*R*T < 65536) :
    0 ≤ dot x y-dot x z ∧ dot x y-dot x z < 65536 := by
  have a := abs_le.mp (score _ _ _ _ hr ht hx hy)
  have b := abs_le.mp (score _ _ _ _ hr ht hx hz)
  constructor <;> linarith

/--
id: F2887
from: [I0425, F1104, F1105, F2749]
keywords: [reciprocal RMSNorm, coordinate pair budget, Q14, head width]

A small reciprocal can violate the global tail energy bound. One pair still fits that budget
for every admissible scale when each input has magnitude at most 2^23.
-/
theorem reciprocal (S h r X : ℤ) (pos : 0 < h) (hr : 0 ≤ r)
    (rootCap : 32*S+4295 < (h+1)^2) (roundCap : (2*r-1)*h ≤ 2^31)
    (pairCap : X ≤ 2^47) (part : X ≤ S) :
    X*r^2 ≤ 136*(2^24)^2 := by
  by_cases big : 17 ≤ r
  · exact (mul_le_mul_of_nonneg_right part (sq_nonneg _)).trans
      (ScoreBounds.tailEnergy _ _ _ pos rootCap roundCap big)
  have small := pow_le_pow_left₀ hr (show r ≤ 16 by omega) 2
  exact (mul_le_mul pairCap small (sq_nonneg _) (by decide)).trans (by decide)

/--
id: F2888
from: [I0425, F2883, F2886]
keywords: [fixed point, integer radius, gap comparison, exact calculation]

Clear a common positive radius denominator for the score and coordinate tests.
-/
theorem clear (S q k E : ℝ) (hp : 0 < S) :
    (2*(q/S+E)*(k/S+E) < 65536 ↔ 2*(q+E*S)*(k+E*S) < 65536*S^2) ∧
    ∀ y, |y| ≤ q/S+1/2 → 2*S*|y| ≤ 2*q+S := by
  constructor
  · rw [← mul_lt_mul_iff_left₀ (show 0 < S^2 by positivity)]
    have eq : 2*(q/S+E)*(k/S+E)*S^2=2*(q+E*S)*(k+E*S) := by field_simp
    rw [eq]
  · intro y h
    have eq : (q/S+1/2)*S=q+S/2 := by field_simp
    linarith only [eq,mul_le_mul_of_nonneg_right h hp.le]

/--
id: F2889
from: [I0425, F2884, F2885, F2886, E02956]
keywords: [256 channels, Q8 phase, 16-bit gap, RMSNorm, balanced gains]

At maximum gains 688 a common 8/8 shift admits this simple sufficient certificate.
-/
theorem hybrid :
    (4295:ℤ)*(688*257)^2 ≤ 4294*16*(256*173)^2 ∧
    (2:ℤ)*(173+8)^2 < 65536 := by
  decide

/--
id: F2890
from: [I0425, F1119, E02963]
keywords: [Qwen3, large score gap, two keys, signed rotation, counterexample]

At layer 11, pair 62 in b77, two distinct positions use the same quantized phase.
This example uses the small exact root branch.
-/
theorem gapExample :
    let A : ℤ := 32*64^2+4295
    let D : ℤ := 367*128
    let q := (828*64*256+D/2)/D
    let k := (852*64*256+D/2)/D
    let l := (852*(-64)*256+D/2)/D
    367^2 ≤ A ∧ A < 368^2 ∧ D < 65536 ∧ q=289 ∧ k=297 ∧ l= -297 ∧
      q*k-q*l=171666 ∧ 65536 ≤ q*k-q*l := by
  decide

/--
id: F2891
from: [I0425, F2887, E02963]
keywords: [Qwen3, joint quantization, signed width, key, counterexample]

A single input coordinate in the fitted position 3804 block exceeds a signed 23-bit key.
-/
theorem keyExample :
    let A : ℤ := 32*1024^2+4295
    let r : ℤ := (2^30+5792/2)/5792
    let k := (r*1024*4667*96+2^23)/2^24
    5792^2 ≤ A ∧ A < 5793^2 ∧ r=185384 ∧ k=5069456 ∧ 2^22 ≤ k := by
  decide

/--
id: F2892
from: [I0425, F2891, E02964]
keywords: [integer factorization, reciprocal gains, coprime values, product error]

The two products force a large key. A unit change allows a small factorization.
-/
theorem refactor (q k l : ℤ) (a : q*k=14001) (b : q*l=180) :
    4667 ≤ |k| ∧ (10:ℤ)*1400=q*k-1 ∧ (10:ℤ)*18=q*l := by
  have eq : q*(23*k-1789*l)=3 := by linear_combination 23*a-1789*b
  have h : |q| ≤ 3 := by
    have c : 1 ≤ |23*k-1789*l| := by
      have n : 23*k-1789*l ≠ 0 := fun e => by rw [e] at eq; omega
      have pos := abs_pos.mpr n
      omega
    have := mul_le_mul_of_nonneg_left c (abs_nonneg q)
    rw [mul_one,← abs_mul,eq] at this
    exact this
  have p := mul_le_mul_of_nonneg_right h (abs_nonneg k)
  rw [← abs_mul,a,abs_of_pos (by decide : (0:ℤ)<14001)] at p
  omega

end
end Akita.HeadBudget
