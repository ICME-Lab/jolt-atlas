import Akita.ProductGrid

/-! I0418. Comparing two rotary operators on all causal positions. -/
namespace Akita.PhaseGram
open Finset ProductGrid
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

def c (x y : I → ℝ) (i j : I) := x i*x j+y i*y j
def s (x y : I → ℝ) (i j : I) := y i*x j-x i*y j
def tri [LinearOrder I] (f : I → I → ℝ) :=
  ∑ i, ∑ j, if j ≤ i then f i j else 0

omit [Fintype I] in
/--
id: F2794
from: [I0418]
keywords: [rotary embedding, score, gain product, relative rotation]

The unrounded score depends on four gain products and two position kernels.
-/
theorem score (x y : I → ℝ) (i j : I) (a b u v p q r t : ℝ) :
    (a*p*x i-b*q*y i)*(u*r*x j-v*t*y j) +
    (a*p*y i+b*q*x i)*(u*r*y j+v*t*x j) =
    (a*u*p*r+b*v*q*t)*c x y i j + (a*v*p*t-b*u*q*r)*s x y i j := by
  unfold c s
  ring

/--
id: F2795
from: [I0418]
keywords: [causal attention, triangular sum, symmetric matrix, diagonal]

A causal sum of a symmetric matrix includes one extra half diagonal.
-/
theorem triangle [LinearOrder I] (f : I → I → ℝ) (sym : ∀ i j, f i j=f j i) :
    2*tri f = (∑ i, ∑ j, f i j) + ∑ i, f i i := by
  have entry (i j : I) :
      (if j ≤ i then f i j else 0)+(if i ≤ j then f j i else 0) =
        f i j + (if i = j then f i j else 0) := by
    rcases lt_trichotomy i j with h | h | h
    · simp [h.le,not_le.mpr h,h.ne,sym i j]
    · subst j
      simp
    · simp [h.le,not_le.mpr h,h.ne']
  unfold tri
  rw [two_mul]
  conv_lhs =>
    rhs
    rw [sum_comm]
  rw [← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_add_distrib]
  simp_rw [entry]
  simp [sum_add_distrib]

/--
id: F2796
from: [I0418, F2795]
keywords: [rotary embedding, Gram matrix, Frobenius norm, cosine kernel, causal]

Four cross moments and a diagonal moment suffice for the causal cosine contraction.
-/
theorem cosine [LinearOrder I] (x y u v : I → ℝ) :
    2*tri (fun i j => c x y i j*c u v i j) =
    (inner x u)^2+(inner x v)^2+(inner y u)^2+(inner y v)^2+
      ∑ i, (x i^2+y i^2)*(u i^2+v i^2) := by
  rw [triangle _ (by intro i j; unfold c; ring)]
  congr 1
  · simp only [inner,pow_two,sum_mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by unfold c; ring
  · exact sum_congr rfl fun i _ => by unfold c; ring

/--
id: F2797
from: [I0418, F2795]
keywords: [rotary embedding, determinant, skew kernel, causal, cross moment]

The causal sine contraction is the determinant of the cross moments.
-/
theorem sine [LinearOrder I] (x y u v : I → ℝ) :
    tri (fun i j => s x y i j*s u v i j) = inner x u*inner y v-inner x v*inner y u := by
  apply mul_left_cancel₀ (show (2:ℝ) ≠ 0 by norm_num)
  rw [triangle _ (by intro i j; unfold s; ring)]
  have hz (i : I) : s x y i i = 0 := by unfold s; ring
  simp only [hz,zero_mul,sum_const_zero,add_zero]
  have split (i j : I) : s x y i j*s u v i j =
      y i*v i*(x j*u j) + x i*u i*(y j*v j) -
        (y i*u i*(x j*v j) + x i*v i*(y j*u j)) := by unfold s; ring
  simp only [split,sum_sub_distrib,sum_add_distrib,← mul_sum,← sum_mul,inner]
  ring

/--
id: F2798
from: [I0418]
keywords: [causal attention, score error, prefix Gram, weighted covariance]

With fixed query and key realizations the weighted squared score is a quadratic form.
-/
theorem gram (w : J → ℝ) (q : I → ℝ) (k : J → I → ℝ) :
    ∑ j, w j*(inner q (k j))^2 =
      ∑ a, ∑ b, q a*q b*∑ j, w j*(k j a*k j b) := by
  simp only [inner,pow_two,sum_mul,mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun b _ => sum_congr rfl fun j _ => by ring

/--
id: F2799
from: [I0418]
keywords: [Softmax, constant offset, square loss, weighted variance]

Centering an error vector removes only the squared row offset.
-/
theorem center (w z : I → ℝ) (m t : ℝ)
    (mean : ∑ i, w i*(z i-m) = 0) :
    ∑ i, w i*(z i-t)^2 =
      (∑ i, w i*(z i-m)^2) + (∑ i, w i)*(m-t)^2 := by
  have split (i : I) : w i*(z i-t)^2 =
      w i*(z i-m)^2 + w i*(m-t)^2 + w i*(z i-m)*(2*(m-t)) := by ring
  simp only [split,sum_add_distrib,← sum_mul,mean,zero_mul,add_zero]

end
end Akita.PhaseGram
