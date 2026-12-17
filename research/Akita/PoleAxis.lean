import Akita.TwoPoints
import Akita.AsymmetricLeaf

/-! I0588. Maintain centered leaves through the low rounds of a paired
product tree and restore the uncompressed terminal messages. -/
namespace Akita.PoleAxis
open Finset TwoPoints
noncomputable section
variable {F I : Type*} [Field F]

/--
id: F3927
from: [I0588, F1473]
keywords: [affine shift, fold invariant, paired leaf, pole]

Every fold keeps both constant offsets, even at Boolean challenges. -/
theorem offset (r z c a b : F) :
    line r (c-a) (c-b) + (z-c) = line r (z-a) (z-b) := by
  unfold line
  ring

/--
id: F3928
from: [I0588, F1474]
keywords: [weighted secant, pole shift, suffix mass, GKR]

The correction is a scalar times the mass of the suffix. All leaves
in this projection have the same shifts, including padded leaves. -/
theorem endpoint (s : Finset I) (w a b : I → F) (u z t : F) :
    (∑ i ∈ s, w i * line u ((z-a i)*(z-b i)) ((t-a i)*(t-b i))) =
      (∑ i ∈ s, w i * ((line u z t-a i)*(line u z t-b i))) +
        (∑ i ∈ s, w i) * corr u (t-z) (t-z) := by
  rw [← sub_eq_iff_eq_add, sum_mul]
  exact scalarProjection s w a b (fun _ => z) (fun _ => t) u

/--
id: F3929
from: [I0588, F1475]
keywords: [quadratic coefficient, copy axis, GKR]

The second difference coefficient is independent of the shift. -/
theorem slope (z a b c d : F) :
    ((z-c)-(z-a))*((z-d)-(z-b)) = (c-a)*(d-b) := by ring

def cubic (p x a b d : F) : F × F × F :=
  let l := p*(1-x)
  let r := p*x-l
  (l*a, l*d+r*(b-a-d), r*d)

/--
id: F3930
from: [I0588, F3928, F3929]
keywords: [cubic message, joint shifts, constant coefficient, sumcheck]

Adding the endpoint correction before the equality factor changes
exactly one transmitted slot, even for zero prefix or zero slope. -/
theorem constantSlot (p x a b d e : F) :
    cubic p x (a+e) (b+e) d =
      ((cubic p x a b d).1 + p*(1-x)*e, (cubic p x a b d).2) := by
  have same : b+e-(a+e)-d = b-a-d := by ring
  dsimp only [cubic]
  rw [same, mul_add (p * (1-x)) a e]

/--
id: F3931
from: [I0588, F3928, F3930]
keywords: [cubic coefficient, normalized suffix, product tree, copy bit]

With a normalized suffix both centered products feed the same
unmodified cubic apart from the stated constant correction. -/
theorem lowRound (s : Finset I) (w a b c d : I → F) (p x u z t : F)
    (hw : ∑ i ∈ s, w i = 1) :
    let v := line u z t
    let h := ∑ i ∈ s, w i * ((c i-a i)*(d i-b i))
    let m := cubic p x (∑ i ∈ s, w i * ((v-a i)*(v-b i)))
      (∑ i ∈ s, w i * ((v-c i)*(v-d i))) h
    cubic p x (∑ i ∈ s, w i * line u ((z-a i)*(z-b i)) ((t-a i)*(t-b i)))
      (∑ i ∈ s, w i * line u ((z-c i)*(z-d i)) ((t-c i)*(t-d i))) h =
      (m.1 + p*(1-x)*corr u (t-z) (t-z), m.2) := by
  dsimp only
  rw [endpoint, endpoint, hw, one_mul, constantSlot]

/--
id: F3932
from: [I0588, F1991, E04177]
keywords: [first moment, second moment, scalar multipliers, 16-bit words]

At the first round the two public moments combine with three base
statistics, before or after weighting. No division is required. -/
theorem moments (s : Finset I) (w a b : I → F) (u z t : F) :
    (∑ i ∈ s, w i * line u ((z-a i)*(z-b i)) ((t-a i)*(t-b i))) =
      (∑ i ∈ s, w i) * line u (z*z) (t*t) -
      (∑ i ∈ s, w i * (a i+b i)) * line u z t +
      ∑ i ∈ s, w i * (a i*b i) := by
  rw [sum_mul, sum_mul, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  unfold line
  ring

/--
id: F3933
from: [I0588, F3927, F3929]
keywords: [terminal endpoints, pole bit, sumcheck, shifted product]

At the actual pole bit the two restored endpoints and their slope
are the uncompressed ones. The sibling fold keeps the chosen shift. -/
theorem restore (u z t a b r : F) :
    let v := line u z t
    let x := v-a
    let y := v-b
    (x+(z-v))*(y+(z-v)) = (z-a)*(z-b) ∧
    (x+(t-v))*(y+(t-v)) = (t-a)*(t-b) ∧
    ((x+(t-v))-(x+(z-v)))*((y+(t-v))-(y+(z-v))) = (t-z)^2 ∧
    line r (x+(z-v)) (x+(t-v)) = line r z t-a ∧
    line r (y+(z-v)) (y+(t-v)) = line r z t-b := by
  dsimp only
  unfold line
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> ring

/--
id: F3934
from: [I0588, F3932]
keywords: [signed product, unsigned words, 16-bit input, scalar range]

The signed product of differences fits a signed 64-bit scalar even
though the positive extreme exceeds the signed 32-bit range. -/
theorem bounds (a b c d : ℤ) (ha : 0 ≤ a ∧ a < 2^16) (hb : 0 ≤ b ∧ b < 2^16)
    (hc : 0 ≤ c ∧ c < 2^16) (hd : 0 ≤ d ∧ d < 2^16) :
    |(c-a)*(d-b)| ≤ 4294836225 ∧ 0 ≤ a*b ∧ a*b ≤ 4294836225 ∧
    0 ≤ a+b ∧ a+b ≤ 131070 := by
  have p : |c-a| ≤ 65535 := by rw [abs_le]; omega
  have q : |d-b| ≤ 65535 := by rw [abs_le]; omega
  rw [abs_mul]
  refine ⟨mul_le_mul p q (abs_nonneg _) (by decide), mul_nonneg ha.1 hb.1, ?_, by omega, by omega⟩
  exact mul_le_mul (show a ≤ 65535 by omega) (show b ≤ 65535 by omega) hb.1 (by decide)

end
end Akita.PoleAxis
