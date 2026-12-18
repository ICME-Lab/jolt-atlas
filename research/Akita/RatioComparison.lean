import Akita.RatioScale

/-! I0685. A relative comparison to the best integer code, even at
arbitrarily small reference error. -/
namespace Akita.RatioComparison
open Finset RatioDirection RatioPenalty RatioScale
variable {I : Type} [Fintype I]

def shortfall (x z : I → ℤ) (R p q : ℤ) := p*den R z-q*num x z

/--
id: F4777
from: [I0685, F4756, F4772, F4773, F4776, E04848, E04850]
keywords: [relative error, real RMS, parametric gap, comparator inequality]

Keep half the competitor shortfall. Equality at positive error
in the resulting relative comparison requires zero shortfall.
-/
theorem weighted (x h z : I → ℤ) (R p q b : ℤ) (a : ℝ)
    (hr : 0 < R) (hb : 0 < b) (ha : 0 < a)
    (base : R^2=Fintype.card I*b^2) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (c : cert x h R p q) :
    2*q*a*((K b-4*b:ℤ):ℝ)*loss x h a+(K b:ℝ)*shortfall x z R p q ≤
    2*q*a*(K b:ℝ)*loss x z a := by
  have m := RatioPenalty.total x h z R p q b hb base c
  have pay : (p:ℝ)*((K b:ℝ)*(den R h-(den R z:ℝ))-4*b*den R h) ≤
      4*(b:ℝ)^2*(K b:ℝ)*shortfall x z R p q := by
    unfold shortfall
    exact_mod_cast m
  have ok : (0:ℝ) ≤ shortfall x z R p q := by
    exact_mod_cast (sub_nonneg.mpr (upper _ _ _ _ _ c z))
  have cap : (0:ℝ) < K b := by exact_mod_cast (show 0 < K b by unfold K; positivity)
  have pp : (0:ℝ) < p := by exact_mod_cast c.1
  obtain ⟨lo,hi⟩ := drift _ _ _ _ _ _ _ hr ha base rad c
  have sk : (q:ℝ)*a*loss x h a = (q*a-p)*den R h := by
    rw [RatioScale.split x h R p q a ha rad,c.2.2.1,sub_self,Int.cast_zero,add_zero]
  have sz : (q:ℝ)*a*loss x z a =
      (q*a-p)*den R z+(shortfall x z R p q:ℝ) := RatioScale.split x z R p q a ha rad
  rw [Int.cast_sub,Int.cast_mul,Int.cast_ofNat]
  apply le_of_mul_le_mul_left _ pp
  linear_combination (2*((q:ℝ)*a-p))*pay + ((K b:ℝ)*shortfall x z R p q)*hi +
    2*(p:ℝ)*((K b:ℝ)-4*b)*sk - 2*(p:ℝ)*(K b:ℝ)*sz

/--
id: F4778
from: [I0685, F4756, F4777, E04845, E04850]
keywords: [best integer approximation, relative distortion, worst case, RMS quantization]

For RMS target b the squared error grows by a factor of at most
(4b²+2b+1)/(4b²−2b+1) against every integer competitor.
The width need not be small relative to the resolution.
-/
theorem relative (x h z : I → ℤ) (R p q b : ℤ) (a : ℝ)
    (hr : 0 < R) (hb : 0 < b) (ha : 0 < a)
    (base : R^2=Fintype.card I*b^2) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (c : cert x h R p q) :
    (4*(b:ℝ)^2-2*b+1)*loss x h a ≤ (4*(b:ℝ)^2+2*b+1)*loss x z a := by
  have m := weighted x h z R p q b a hr hb ha base rad c
  have pq : (0:ℝ) < q := by exact_mod_cast c.2.1
  have cap : (0:ℝ) < K b := by exact_mod_cast (show 0 < K b by unfold K; positivity)
  have ok : (0:ℝ) ≤ shortfall x z R p q := by
    exact_mod_cast (sub_nonneg.mpr (upper _ _ _ _ _ c z))
  have rest := (le_add_of_nonneg_right (mul_nonneg cap.le ok)).trans m
  unfold K at rest
  push_cast at rest
  apply le_of_mul_le_mul_left _ (show 0 < 2*(q:ℝ)*a by positivity)
  linarith only [rest]

end Akita.RatioComparison
