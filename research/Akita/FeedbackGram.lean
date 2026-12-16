import Akita.RetentionEnergy

/-! I0431. Conditional second moments with a shared key and scalar target. -/
namespace Akita.FeedbackGram
open Finset Readback DeltaEnergy
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]

def step (x k : I → ℝ) (b v : ℝ) := write x k b (b*v)

/--
id: F2942
from: [I0431, F2673, F2932]
keywords: [rank-one write, paired states, cross moment, common key]

The inner product after two writes uses just two directional reads
and their product when the common key has norm one. -/
theorem product (x y k : I → ℝ) (b c v u : ℝ) (norm : DeltaEnergy.sq k=1) :
    dot (step x k b v) (step y k c u) =
    dot x y + b*(1-c)*(v*dot k y) + c*(1-b)*(u*dot k x)
      - (b+c-b*c)*(dot k x*dot k y) + b*c*(v*u) := by
  have cross (p q : ℝ) :
      dot (fun i => x i + k i*p) (fun i => y i+k i*q) =
      dot x y + p*dot k y + q*dot k x + (p*q)*DeltaEnergy.sq k := by
    unfold dot DeltaEnergy.sq
    simp only [mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  unfold step write
  rw [cross,norm]
  ring

/--
id: F2943
from: [I0431, F2942]
keywords: [conditional mean, isotropic key, paired update, covariance, Gated DeltaNet]

Sum over a finite set of outcomes. A common zero first mixed moment
with each direction and one key cross moment suffice. -/
theorem moment (x y : I → ℝ) (k : J → I → ℝ) (v u : J → ℝ) (b c d r : ℝ)
    (norm : ∀ j, DeltaEnergy.sq (k j)=1)
    (left : ∑ j, v j*dot (k j) y=0)
    (right : ∑ j, u j*dot (k j) x=0)
    (iso : ∑ j, dot (k j) x*dot (k j) y=Fintype.card J*d*dot x y)
    (corr : ∑ j, v j*u j=Fintype.card J*r) :
    ∑ j, dot (step x (k j) b (v j)) (step y (k j) c (u j)) =
      Fintype.card J * ((1-(b+c-b*c)*d)*dot x y + b*c*r) := by
  simp only [product x y _ b c _ _ (norm _),sum_add_distrib,sum_sub_distrib,
    ← mul_sum,left,right,iso,corr,sum_const,card_univ,nsmul_eq_mul]
  ring

/--
id: F2944
from: [I0431, F2943]
keywords: [frozen prefix, paired covariance, conditional expectation, Gram matrix]

A frozen vector is the special case of a zero second gate.
Its cross moment decays with a different multiplier. -/
theorem frozen (x y : I → ℝ) (k : J → I → ℝ) (v : J → ℝ) (b d : ℝ)
    (norm : ∀ j, DeltaEnergy.sq (k j)=1)
    (left : ∑ j, v j*dot (k j) y=0)
    (iso : ∑ j, dot (k j) x*dot (k j) y=Fintype.card J*d*dot x y) :
    ∑ j, dot (step x (k j) b (v j)) y =
      Fintype.card J * ((1-b*d)*dot x y) := by
  have z (w : I → ℝ) : step y w 0 0=y := by funext i; simp [step,write]
  simpa only [z,mul_zero,add_zero,sub_zero] using
    moment x y k v (fun _ => 0) b 0 d 0 norm left (by simp) iso (by simp)

/--
id: F2945
from: [I0431, F2935, F2937, F2943]
keywords: [state difference, common forcing, exact contraction, Gated DeltaNet]

For equal gates and values the mean squared discrepancy is
multiplied by the paired contraction. -/
theorem distance (x y : I → ℝ) (k : J → I → ℝ) (v : J → ℝ) (b d : ℝ)
    (norm : ∀ j, DeltaEnergy.sq (k j)=1)
    (iso : ∑ j, dot (k j) (x-y)*dot (k j) (x-y)=
      Fintype.card J*d*dot (x-y) (x-y)) :
    ∑ j, DeltaEnergy.sq (step x (k j) b (v j) - step y (k j) b (v j)) =
      Fintype.card J * ((1-(2*b-b*b)*d)*DeltaEnergy.sq (x-y)) := by
  have cancel (w : I → ℝ) (z : ℝ) :
      step x w b z-step y w b z=step (x-y) w b 0 := by
    unfold step
    rw [RetentionEnergy.correction _ _ _ _ _ b]
    simp [RetentionEnergy.difference]
  have diag (z : I → ℝ) : dot z z=DeltaEnergy.sq z := by
    simp only [dot,DeltaEnergy.sq,pow_two]
  simp only [cancel]
  simpa only [diag,mul_zero,add_zero,two_mul] using
    moment (x-y) (x-y) k (fun _ => 0) (fun _ => 0) b b d 0 norm
      (by simp) (by simp) iso (by simp)

/--
id: F2946
from: [I0431, F2686, F2694]
keywords: [expiration, bucket subtraction, Gram matrix, linear update]

All pairings after dropping a prefix and changing units are linear
combinations of the old pairings. -/
theorem delete (x y t u : I → ℝ) (a b : ℝ) :
    dot (scale a (x-t)) (scale b (y-u)) =
    a*b*(dot x y-dot t y-dot x u+dot t u) := by
  simp only [dot,scale,Pi.sub_apply,← sum_sub_distrib,← sum_add_distrib,mul_sum]
  exact sum_congr rfl fun _ _ => by ring

omit [Fintype I] [Fintype J] in
/--
id: F2947
from: [I0431, F2943, F2944]
keywords: [paired contraction, frozen memory, feedback, independent directions]

The frozen multiplier is at least the joint multiplier for equal
gates between zero and one and reciprocal dimension at most one. -/
theorem factors (b d : ℝ) (lo : 0 ≤ b) (hi : b ≤ 1) (pos : 0 ≤ d) (dim : d ≤ 1) :
    0 ≤ 1-(2*b-b*b)*d ∧ 1-(2*b-b*b)*d ≤ 1-b*d ∧ 1-b*d ≤ 1 := by
  constructor
  · nlinarith only [dim,mul_nonneg (sq_nonneg (1-b)) pos]
  constructor
  · nlinarith only [mul_nonneg (mul_nonneg lo (sub_nonneg.mpr hi)) pos]
  · exact sub_le_self _ (mul_nonneg lo pos)

end
end Akita.FeedbackGram
