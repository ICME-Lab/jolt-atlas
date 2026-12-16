import Akita.FpMask
import Akita.OrbitMoments

/-! I0403. Randomize the digit encoding of a fixed, known mask.
The original challenge and read stay fixed. -/
namespace Akita.MaskTranslation
open Finset
noncomputable section

variable {F I Ω : Type*} [Field F]
def form (x : F) (a z : F × F) : F := x + a.1*z.1 + a.2*z.2

/--
id: F2703
from: [I0403, F2652, E02800, E02801, E02803]
keywords: [affine mask, pairwise independence, nonproportional directions, public encoding]

A uniform pair gives independent base coordinates for any
two distinct directions, even with arbitrary fixed offsets. -/
theorem pair [Fintype F] (x y : F) (a b : F × F) (det : a.1*b.2-a.2*b.1 ≠ 0) :
    Function.Bijective fun z => (form x a z, form y b z) := by
  suffices h : Function.Injective fun z => (form x a z, form y b z) from
    ⟨h,Finite.injective_iff_surjective.mp h⟩
  intro u v eq
  obtain ⟨h,g⟩ := Prod.mk.inj eq
  unfold form at h g
  apply Prod.ext
  · apply sub_eq_zero.mp
    apply (mul_eq_zero.mp (show (a.1*b.2-a.2*b.1)*(u.1-v.1)=0 from ?_)).resolve_left det
    linear_combination b.2*h-a.2*g
  · apply sub_eq_zero.mp
    apply (mul_eq_zero.mp (show (a.1*b.2-a.2*b.1)*(u.2-v.2)=0 from ?_)).resolve_left det
    linear_combination a.1*g-b.1*h

/--
id: F2704
from: [I0403, F2266, F2703, E02800, E02803]
keywords: [centered envelope, covariance, exact second moment]

The off-diagonal terms vanish for any centered digit statistic. -/
theorem cross [Fintype F] (x y : F) (a b : F × F) (det : a.1*b.2-a.2*b.1 ≠ 0)
    (g : F → ℝ) (mean : ∑ t, g t = 0) :
    ∑ z, g (form x a z) * g (form y b z) = 0 := by
  let e := Equiv.ofBijective _ (pair x y a b det)
  have eq := e.sum_comp (fun z => g z.1 * g z.2)
  refine eq.trans ?_
  rw [Fintype.sum_prod_type]
  simp only [← mul_sum,mean,mul_zero,sum_const_zero]

/--
id: F2705
from: [I0403, F2704, E02800, E02803]
keywords: [centered sum, second moment, pairwise independence]

The total squared deviation needs only the individual terms. -/
theorem variance [Fintype Ω] [Fintype I] (x : I → Ω → ℝ)
    (orth : ∀ i j, i ≠ j → ∑ z, x i z * x j z = 0) :
    ∑ z, (∑ i, x i z)^2 = ∑ i, ∑ z, (x i z)^2 := by
  classical
  simp only [sq,sum_mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_eq_single i (fun j _ ne => orth i j ne.symm) (by simp)

/--
id: F2706
from: [I0403, F2268, F2705, E02797, E02803]
keywords: [Cantelli inequality, one-sided variance, bad masks, finite probability]

A shifted square bounds the number of masks that cross a
positive one-sided gap. V bounds the average squared deviation. -/
theorem cantelli [Fintype Ω] (s : Finset Ω) (x : Ω → ℝ) (D V : ℝ)
    (pos : 0 < D) (non : 0 ≤ V) (mean : ∑ z, x z = 0)
    (var : ∑ z, x z^2 ≤ Fintype.card Ω*V) (bad : ∀ z ∈ s, D ≤ x z) :
    (s.card:ℝ)*(V+D^2) ≤ Fintype.card Ω*V := by
  have base : 0 < V+D^2 := by positivity
  apply (mul_le_mul_iff_left₀ base).mp
  calc
    _ = ∑ _z ∈ s, (V+D^2)^2 := by rw [sum_const,nsmul_eq_mul]; ring
    _ ≤ ∑ z ∈ s, (V+D*x z)^2 := by
      refine sum_le_sum fun z hz => ?_
      have le : V+D^2 ≤ V+D*x z := by nlinarith only [bad z hz,pos]
      gcongr
    _ ≤ ∑ z, (V+D*x z)^2 :=
      sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun _ _ _ => sq_nonneg _)
    _ = (Fintype.card Ω:ℝ)*V^2 + 2*V*D*(∑ z, x z) + D^2*∑ z, x z^2 := by
      rw [← card_univ,← nsmul_eq_mul,← sum_const,mul_sum,mul_sum,
        ← sum_add_distrib,← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    _ ≤ _ := by rw [mean]; nlinarith only [mul_le_mul_of_nonneg_left var (sq_nonneg D)]

/--
id: F2707
from: [I0403, F2156, F2703, E02803]
keywords: [row moments, affine mask, registered correction, exact decoder]

Two registered moments undo the translation for every row.
They can be shared by both components of an extension read. -/
theorem decode [Fintype I] (x w : I → F) (a : I → F × F) (z : F × F) :
    (∑ i, w i * form (x i) (a i) z) - z.1*(∑ i, w i*(a i).1) -
      z.2*(∑ i, w i*(a i).2) = ∑ i, w i*x i := by
  simp only [form,mul_sum,← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F2708
from: [I0403, F2703, F2707, E02801]
keywords: [change of basis, extension field, determinant, two linear forms]

Two independent passing forms determine the original components
when the public directions are already distinct. -/
theorem recover (a b : F × F) (x y : F) (det : a.1*b.2-a.2*b.1 ≠ 0) :
    let u := form 0 a (x,y)
    let v := form 0 b (x,y)
    (b.2*u-a.2*v)/(a.1*b.2-a.2*b.1) = x ∧
      (a.1*v-b.1*u)/(a.1*b.2-a.2*b.1) = y := by
  simp only [form,zero_add]
  constructor <;> apply (div_eq_iff det).mpr <;> ring

end
end Akita.MaskTranslation
