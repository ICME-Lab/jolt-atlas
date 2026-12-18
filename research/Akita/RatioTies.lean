import Akita.RatioComparison

/-! I0685. Two different sharp examples for the same lower half tie. -/
namespace Akita.RatioTies
open Finset RatioDirection RatioPenalty RatioScale RatioComparison
variable {I : Type} [Fintype I]

def input (h : I → ℤ) (i : I) := 2*h i-1
def lower (h : I → ℤ) (i : I) := h i-1

/--
id: F4779
from: [I0684, I0685, F3039, F4756, E04845, E04850]
keywords: [half tie, simultaneous ties, parametric gap, exact radius]

At scale two a lower tie on every coordinate is admissible exactly
at a signed energy identity. Decrementing all words then ties in score.
-/
theorem ties (h : I → ℤ) (R : ℤ) :
    cert (input h) h R 2 1 ∧ shortfall (input h) (lower h) R 2 1=0 ↔
      RatioDirection.norm h-R^2=∑ i, h i := by
  have eq : num (input h) h = 4*RatioDirection.norm h-2*∑ i, h i := by
    simp only [num,input,RatioDirection.norm,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have same : shortfall (input h) (lower h) R 2 1=shortfall (input h) h R 2 1 := by
    have row (z : I → ℤ) : shortfall (input h) z R 2 1 =
        2*R^2+∑ i, (2*(z i)^2-2*(input h i*z i)) := by
      simp only [shortfall,den,num,RatioDirection.norm,sum_sub_distrib,← mul_sum]
      ring
    rw [row,row]
    refine congrArg _ (sum_congr rfl fun _ _ => ?_)
    unfold lower input
    ring
  rw [same]
  unfold cert shortfall den
  rw [eq]
  have ok : code (input h) 2 1=h := by
    funext i
    rw [code,RadiusCrossing.nearest _ _ _ (by decide)]
    unfold input
    omega
  simp only [ok,and_true,one_mul]
  constructor
  · rintro ⟨⟨_,_,e⟩,_⟩
    linarith only [e]
  · intro e
    exact ⟨⟨by decide,by decide,by linarith only [e]⟩,by linarith only [e]⟩

/--
id: F4780
from: [I0684, I0685, F4767, F4779, E04845]
keywords: [sharp angular bound, simultaneous ties, zero signed sum, discrete direction]

A zero-sum code on the exact sphere attains the angular inequality.
-/
theorem angular (h : I → ℤ) (R : ℤ)
    (en : RatioDirection.norm h=R^2) (bal : ∑ i, h i=0) :
    cert (input h) h R 2 1 ∧
    16*R^2*RatioDirection.norm (input h)*RatioDirection.norm h =
      (4*R^2+Fintype.card I)*(num (input h) h)^2 := by
  have c := ((ties h R).mpr (by rw [en,bal,sub_self])).1
  have f : RatioDirection.norm (input h) =
      4*RatioDirection.norm h-4*(∑ i, h i)+∑ _i : I, (1:ℤ) := by
    simp only [input,RatioDirection.norm,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have s := c.2.2.1
  rw [one_mul,den,en] at s
  rw [en,bal,sum_const,card_univ,nsmul_eq_mul] at f
  refine ⟨c,?_⟩
  rw [en,f,s]
  ring

abbrev Four := Bool × Bool
def high (b : ℤ) (i : Four) := if i.1 then b+1 else b

/--
id: F4781
from: [I0685, F4773, F4775, F4778, F4779, E04845, E04850]
keywords: [sharp distortion, RMS resolution, four coordinates, half tie, positive error]

For every positive b, two b and two b+1 attain the relative bound
against the competitor one step lower everywhere. Its loss is positive.
-/
theorem sharp (b : ℤ) (hb : 0 < b) :
    let h := high b
    let x := input h
    let a := Real.sqrt (RatioDirection.norm x) / ((2*b:ℤ):ℝ)
    cert x h (2*b) 2 1 ∧ 0 < loss x (lower h) a ∧
      (4*(b:ℝ)^2-2*b+1)*loss x h a =
      (4*(b:ℝ)^2+2*b+1)*loss x (lower h) a := by
  let h := high b
  let x := input h
  let a := Real.sqrt (RatioDirection.norm x) / ((2*b:ℤ):ℝ)
  obtain ⟨c,low⟩ := (ties h (2*b)).mpr (by
    simp [h,high,RatioDirection.norm,Four,Fintype.sum_prod_type]
    ring)
  have hr : 0 < 2*b := by omega
  have ha : 0 < a ∧ a^2*((2*b:ℤ):ℝ)^2=(RatioDirection.norm x:ℝ) :=
    realDivisor _ _ _ _ _ hr c
  have nx : RatioDirection.norm x=4*(4*b^2+1) := by
    simp [x,h,input,high,RatioDirection.norm,Four,Fintype.sum_prod_type]
    ring
  have big : 2 < a := by
    have g := ha.2
    rw [nx] at g
    push_cast at g
    by_contra! bad
    have t := mul_nonneg (sub_nonneg.mpr bad) (show 0 ≤ (2+a)*(b:ℝ)^2 by
      have := ha.1
      positivity)
    linarith only [g,t]
  have d1 : den (2*b) h=2*(4*b^2+2*b+1) := by
    simp [den,h,high,RatioDirection.norm,Four,Fintype.sum_prod_type]
    ring
  have d2 : den (2*b) (lower h)=2*(4*b^2-2*b+1) := by
    simp [den,h,high,lower,RatioDirection.norm,Four,Fintype.sum_prod_type]
    ring
  have value (z : Four → ℤ) (ok : shortfall x z (2*b) 2 1=0) :
      a*loss x z a=(a-2)*den (2*b) z := by
    have s := RatioScale.split x z (2*b) 2 1 a ha.1 ha.2
    unfold shortfall at ok
    rw [ok] at s
    simpa only [Int.cast_zero,Int.cast_one,Int.cast_ofNat,one_mul,add_zero] using s
  have lo := value (lower h) low
  have hi := value h (sub_eq_zero.mpr c.2.2.1.symm)
  have lpos : 0 < loss x (lower h) a :=
    pos_of_mul_pos_right (lo.symm ▸ mul_pos (sub_pos.mpr big)
      (show (0:ℝ) < den (2*b) (lower h) by exact_mod_cast positive _ _ hr)) ha.1.le
  rw [d1] at hi
  rw [d2] at lo
  push_cast at hi lo
  refine ⟨c,lpos,?_⟩
  apply mul_left_cancel₀ ha.1.ne'
  change a*(_*loss x h a)=a*(_*loss x (lower h) a)
  linear_combination (4*(b:ℝ)^2-2*b+1)*hi - (4*(b:ℝ)^2+2*b+1)*lo

end Akita.RatioTies
