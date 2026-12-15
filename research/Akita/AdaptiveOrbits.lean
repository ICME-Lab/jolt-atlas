import Akita.OrbitProjection
import Akita.Signs
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! I0297. Signed upper digits and equivariant orbit lists. -/
namespace Akita.AdaptiveOrbits
open Finset
set_option exponentiation.threshold 512

def upper (c z : ℤ) : ℤ := (z+c)/(2*c+1)
def lower (c z : ℤ) : ℤ := z - (2*c+1)*upper c z

/--
id: F2076
from: [I0297]
keywords: [balanced integer, odd radix, signed decomposition]

The high digit can be left unsplit precisely when its own
shortness certificate is adequate. The low digit is always short.
-/
theorem split (z c : ℤ) (hc : 0 ≤ c) :
    |lower c z| ≤ c ∧ z = lower c z + (2*c+1)*upper c z := by
  have hp : 0 < 2*c+1 := by omega
  have a := Int.ediv_mul_le (z+c) hp.ne'
  have b := Int.lt_ediv_add_one_mul_self (z+c) hp
  unfold lower upper
  rw [abs_le]
  refine ⟨⟨?_,?_⟩,by ring⟩ <;> linarith

/--
id: F2077
from: [I0297, F2076]
keywords: [mixed radix, centered rounding, nested division]

Splitting an upper digit again gives the centered quotient by the
product of the radices even when the two bases differ.
-/
theorem nested (z c b : ℤ) (hc : 0 ≤ c) (hb : 0 ≤ b) :
    upper b (upper c z) = upper (c+(2*c+1)*b) z := by
  obtain ⟨d,e⟩ := split z c hc
  obtain ⟨h,f⟩ := split (upper c z) b hb
  let a := c+(2*c+1)*b
  have ha : 0 ≤ a := by unfold a; positivity
  have pos : 0 < 2*a+1 := by omega
  have both : |lower c z + (2*c+1)*lower b (upper c z)| ≤ a := by
    refine (abs_add_le ..).trans (add_le_add d ?_)
    rw [abs_mul,abs_of_nonneg (show 0 ≤ 2*c+1 by omega)]
    exact mul_le_mul_of_nonneg_left h (by omega)
  rw [abs_le] at both
  have eq : z = lower c z + (2*c+1)*lower b (upper c z) +
      (2*a+1)*upper b (upper c z) := by
    unfold a
    linear_combination e + (2*c+1)*f
  change upper b (upper c z) = (z+a)/(2*a+1)
  apply le_antisymm
  · rw [Int.le_ediv_iff_mul_le pos]
    linarith [both.1]
  · apply Int.lt_add_one_iff.mp
    rw [Int.ediv_lt_iff_lt_mul pos]
    linarith [both.2]

/--
id: F2078
from: [I0297, F2076]
keywords: [tail energy, centered quotient, integer moment]

The squared loss into an upper digit has a sharp universal factor.
-/
theorem energy (z c : ℤ) (hc : 0 ≤ c) : (c+1)^2 * upper c z ^ 2 ≤ z^2 := by
  obtain ⟨d,e⟩ := split z c hc
  rw [abs_le] at d
  have a : |(c+1)*upper c z| ≤ |z| := by
    rcases lt_trichotomy (upper c z) 0 with a|a|a
    · rw [abs_of_nonpos (mul_nonpos_of_nonneg_of_nonpos (by omega) a.le)]
      exact le_trans (by nlinarith [d.2, show upper c z ≤ -1 by omega]) (neg_le_abs z)
    · rw [a,mul_zero,abs_zero]
      exact abs_nonneg _
    · rw [abs_of_nonneg (mul_nonneg (by omega) a.le)]
      exact le_trans (by nlinarith [d.1, show 1 ≤ upper c z by omega]) (le_abs_self z)
  have h := pow_le_pow_left₀ (abs_nonneg _) a 2
  rwa [sq_abs, sq_abs, mul_pow] at h

/--
id: F2079
from: [I0297, F2078]
keywords: [sharpness, nearest integer, first omitted value]

Magnitude c+1 attains the second moment factor.
-/
theorem attained (c : ℤ) : upper c (c+1) = 1 := by
  unfold upper
  rw [show c+1+c = 2*c+1 by ring, Int.ediv_self (by omega)]

variable {I J K : Type*} [Fintype I]

/--
id: F2080
from: [I0297, F2078]
keywords: [sparse orbit, model registration, histogram moment, tail allocation]

Each orbit still requiring another plane consumes a known positive
amount of the original squared mass. No independence is necessary.
-/
theorem extra [Fintype J] (c V : ℤ) (hc : 0 ≤ c) (w : J → I → ℤ) (bad : Finset J)
    (fail : ∀ j ∈ bad, V < ∑ i, upper c (w j i) ^ 2) :
    (bad.card : ℤ) * ((c+1)^2 * (V+1)) ≤ ∑ j, ∑ i, (w j i)^2 := by
  calc
    _ = ∑ _ ∈ bad, (c+1)^2 * (V+1) := by rw [sum_const,nsmul_eq_mul]
    _ ≤ ∑ j ∈ bad, ∑ i, (w j i)^2 := by
      refine sum_le_sum fun j hj => ?_
      have step := mul_le_mul_of_nonneg_left (Int.add_one_le_of_lt (fail j hj))
        (sq_nonneg (c+1))
      rw [mul_sum] at step
      exact step.trans (sum_le_sum fun i _ => energy (w j i) c hc)
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun j _ _ =>
      sum_nonneg fun _ _ => sq_nonneg _

/--
id: F2081
from: [I0297]
keywords: [coefficient energy, distinct shifts, subring orbit, clipping]

For one output use any threshold between ordinary values and the
largest outliers. Each selected value must occur at most once.
-/
theorem selected (s : Finset I) (w : I → ℤ) (t : ℤ) :
    ∑ i ∈ s, w i ^ 2 ≤ (s.card : ℤ)*t + ∑ i, max (w i ^ 2-t) 0 := by
  have a : (∑ i ∈ s, w i ^ 2) ≤ ∑ i ∈ s, (t+max (w i ^ 2-t) 0) := by
    exact sum_le_sum fun i _ => by omega
  rw [sum_add_distrib,sum_const,nsmul_eq_mul] at a
  exact a.trans (add_le_add le_rfl (sum_le_sum_of_subset_of_nonneg
    (subset_univ _) fun _ _ _ => le_max_right ..))

/--
id: F2082
from: [I0297, F2081]
keywords: [support certificate, low-bit coefficients, quadratic budget]

A width bound can certify the whole choice of shift positions.
-/
theorem capped (s : Finset I) (w : I → ℤ) (b : ℤ)
    (cap : ∀ i, |w i| ≤ b) (room : (s.card : ℤ)*b^2 ≤ 4571136) :
    ∑ i ∈ s, w i ^ 2 ≤ 4571136 := by
  have z (i : I) : max (w i ^ 2 - b^2) 0 = 0 := by
    apply max_eq_right
    rw [sub_nonpos,← sq_abs (w i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (cap i) _
  have h := selected s w (b^2)
  simp only [z,sum_const_zero,add_zero] at h
  exact h.trans room

section Rings
variable {R W V : Type*} [CommRing R] [AddCommGroup W] [Module R W]
  [AddCommGroup V] [Module R V] [Fintype K]

noncomputable def expand [DecidableEq J] (loc : K → J) (scale : K → R) :
    (K → W) →ₗ[R] (J → W) where
  toFun := fun x j => ∑ k, if loc k = j then scale k • x k else 0
  map_add' := by
    intro x y
    funext j
    simp only [Pi.add_apply,← sum_add_distrib]
    refine sum_congr rfl ?_
    intro k _
    split <;> simp [smul_add]
  map_smul' := by
    intro a x
    funext j
    simp only [RingHom.id_apply, Pi.smul_apply, smul_sum]
    refine sum_congr rfl ?_
    intro k _
    split
    · exact smul_comm ..
    · rw [smul_zero]

/--
id: F2083
from: [I0297, F0005]
keywords: [sparse digit, packed response, linear read, subring orbit]

An authenticated placement and radix per complete orbit suffices.
Several planes may contribute to one destination. The final read is
allowed to depend on the application if it is common across mixed rows.
-/
theorem restore [DecidableEq J] (loc : K → J) (scale : K → R)
    (H : (J → W) →ₗ[R] V) (s : I → R) (a : I → K → W) :
    H (expand loc scale (Fold.response s a)) =
      Fold.response s (H ∘ expand loc scale ∘ a) := by
  rw [Fold.map_response, Fold.map_response]

/--
id: F2084
from: [I0297]
keywords: [coordinate mask, signed permutation, subring shift, equivariance]

A diagonal mask commutes with a signed shift exactly when its values
agree on the endpoints of every shift edge.
-/
theorem mask (next : J → J) (sign d : J → R) (unit : ∀ j, IsUnit (sign j)) :
    (∀ x : J → R, ∀ j, d j * (sign j * x (next j)) =
      sign j * (d (next j) * x (next j))) ↔ (∀ j, d j = d (next j)) := by
  constructor
  · intro h j
    have e := h (fun _ => 1) j
    rw [mul_one,mul_one,mul_comm (d j)] at e
    exact (unit j).mul_right_inj.mp e
  · intro h x j
    rw [h j,mul_left_comm]

end Rings

/--
id: F2085
from: [I0297, F0047, E02416]
keywords: [sign tail, joint overflow, Akita, signed 16 bit, energy budget]

At most two to the power minus 136 of the full sign cube can push any
intended projected digit outside the safe interval. Shared signs are
allowed. Every coefficient has to meet its own conditional energy bound.
-/
theorem overflow [Fintype J] [DecidableEq I] (w : J → I → ℝ)
    (count : Fintype.card J ≤ 2^31) (bound : ∀ j, ∑ i, w j i ^ 2 ≤ 4571136)
    (bad : Finset (I → Bool)) (large : ∀ u ∈ bad, ∃ j,
      32768 ≤ |Fold.signed (w j) u|) :
    (bad.card : ℝ) * 2^136 ≤ Fintype.card (I → Bool) := by
  have h := Fold.joint_tail w (by norm_num) (by norm_num) bound bad large
  have cap : (Fintype.card J : ℝ) ≤ 2^31 := by exact_mod_cast count
  have num : (2:ℝ)^168 ≤ Real.exp (32768^2 / (2 * 4571136)) := by
    calc
      _ ≤ (2.718:ℝ)^117 := by norm_num
      _ ≤ Real.exp 1 ^ 117 := pow_le_pow_left₀ (by norm_num)
        (by linarith [Real.exp_one_gt_d9]) _
      _ ≤ _ := by rw [← Real.exp_nat_mul,Real.exp_le_exp]; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2^136)).trans ?_
  rw [neg_div,Real.exp_neg]
  calc
    _ ≤ 2^31 * (2 * (Fintype.card (I → Bool) : ℝ) * ((2:ℝ)^168)⁻¹) * 2^136 := by gcongr
    _ = _ := by ring

end Akita.AdaptiveOrbits
