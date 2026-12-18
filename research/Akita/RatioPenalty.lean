import Akita.RatioAngle
import Akita.MomentTail

/-! I0685. Price a possible increase of the denominator against
the discrete shortfall of any competing vector. -/
namespace Akita.RatioPenalty
open Finset RatioDirection RatioAngle
variable {I : Type} [Fintype I]

def K (b : ℤ) := 4*b^2+2*b+1
def jumps (h z : I → ℤ) := ∑ i, |z i-h i| *(|z i-h i|-1)

/--
id: F4770
from: [I0278, I0685, F1880, F1881, F4091, E04846, E04847]
keywords: [integer chord, denominator increment, quadratic penalty, signed difference]

The one-step price is exact at magnitudes b and b+1. The excess
for larger changes is charged to the consecutive product.
-/
theorem price (h z b : ℤ) (hb : 0 < b) :
    b*K b*(h^2-z^2) ≤ 4*b^2*(b^2+h^2)+(h^2-|h|-b^2) +
      4*b^3*K b*(|z-h| *(|z-h|-1)) := by
  let a := |h|
  let k := |z-h|
  have tri (t : ℤ) : 0 ≤ t*(t-1) := by
    rw [← MomentTail.twice]
    exact mul_nonneg (by decide) (MomentTail.pos _)
  have base : h^2-z^2 ≤ 2*a*k-k^2 := by
    have up := neg_le_abs (h*(z-h))
    rw [abs_mul] at up
    unfold a k
    rw [sq_abs]
    linarith only [up]
  have pos : 0 < K b := by unfold K; positivity
  apply (mul_le_mul_of_nonneg_left base (mul_pos hb pos).le).trans
  change _ ≤ 4*b^2*(b^2+h^2)+(h^2-a-b^2)+4*b^3*K b*(k*(k-1))
  have eq : h^2 = a^2 := (sq_abs h).symm
  rw [eq]
  have b1 : 1 ≤ b^2 := by nlinarith only [hb]
  rcases lt_trichotomy k 1 with low|one|big
  · have kn : 0 ≤ k := abs_nonneg _
    rw [show k=0 by omega]
    linarith only [tri a, mul_nonneg (show 0 ≤ b^2 by positivity) (sq_nonneg a),
      mul_nonneg (sq_nonneg b) (show 0 ≤ 4*b^2-1 by omega)]
  · rw [one]
    unfold K
    linarith only [mul_nonneg (show 0 ≤ 4*b^2+1 by positivity) (tri (a-b))]
  · have twice : k^2 ≤ 2*(k*(k-1)) := by nlinarith only [big]
    have cap : K b ≤ 8*b^2 := by unfold K; nlinarith only [hb]
    have room : (K b)^2*k^2 ≤ 16*b^2*K b*(k*(k-1)) :=
      calc
        _ = K b*(K b*k^2) := by ring
        _ ≤ K b*(8*b^2*(2*(k*(k-1)))) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul cap twice (sq_nonneg k) (by positivity)) pos.le
        _ = _ := by ring
    have ok : 0 ≤ b*K b*k^2 := by positivity
    linarith only [sq_nonneg (4*b*a-K b*k),room,ok,tri a,
      mul_nonneg (sq_nonneg b) (show 0 ≤ 4*b^2-1 by omega),
      mul_nonneg (show 0 ≤ (b-1)*b^2*K b by
        have : 0 ≤ b-1 := by omega
        positivity) (tri k)]

/--
id: F4771
from: [I0685, F3039, F4755, F4765, E04847]
keywords: [integer shortfall, rounding slack, squared error, multi-step change]

The shortfall below the maximum pays for all displacements
beyond a single step, including at negative half ties.
-/
theorem charge (x h z : I → ℤ) (R p q : ℤ) (c : cert x h R p q) :
    p*jumps h z ≤ p*den R z-q*num x z := by
  have per (i : I) : p*(|z i-h i| *(|z i-h i|-1)) ≤
      (p*(z i)^2-q*(2*(x i*z i)))-(p*(h i)^2-q*(2*(x i*h i))) := by
    have cell := (RadiusCrossing.nearest (q*x i) p (h i) c.1).mp (congrFun c.2.2.2 i)
    have up := le_abs_self (2*(q*x i-p*h i)*(z i-h i))
    rw [abs_mul] at up
    have bound := up.trans (mul_le_mul_of_nonneg_right
      (abs_le.mpr ⟨cell.1,cell.2.le⟩) (abs_nonneg _))
    have eq := congrArg (fun m => p*m) (sq_abs (z i-h i))
    dsimp only at eq
    linarith only [bound,eq]
  have agg := sum_le_sum (s:=univ) fun i _ => per i
  simp only [sum_sub_distrib,← mul_sum] at agg
  have tie := c.2.2.1
  unfold den num RatioDirection.norm at tie
  unfold den num jumps RatioDirection.norm
  linarith only [agg,tie]

/--
id: F4772
from: [I0685, F1881, F4768, F4770, F4771, E04847]
keywords: [RMS scale, fractional gap, worst case, denominator ratio, optimal rounding]

Against any integer competitor the loss in denominator control
is paid by its own exact parametric shortfall.
-/
theorem total (x h z : I → ℤ) (R p q b : ℤ) (hb : 0 < b)
    (rad : R^2=Fintype.card I*b^2) (c : cert x h R p q) :
    p*(K b*(den R h-den R z)-4*b*den R h) ≤
      4*b^2*K b*(p*den R z-q*num x z) := by
  have agg := sum_le_sum (s:=univ) fun i _ => price (h i) (z i) b hb
  simp only [sum_add_distrib,sum_sub_distrib,← mul_sum,sum_const,card_univ,nsmul_eq_mul] at agg
  have bd := (abs_le.mp (budget _ _ _ _ _ c).1).2
  have step : b*(K b*(den R h-den R z)-4*b*den R h) ≤ 4*b^3*K b*jumps h z := by
    unfold den jumps RatioDirection.norm
    unfold RatioDirection.norm mass at bd
    rw [rad] at bd ⊢
    linarith only [agg,bd]
  have pos : 0 < K b := by unfold K; positivity
  have pp := c.1
  apply le_of_mul_le_mul_left _ hb
  linear_combination p * step + (4*b^3*K b)*charge x h z R p q c

end Akita.RatioPenalty
