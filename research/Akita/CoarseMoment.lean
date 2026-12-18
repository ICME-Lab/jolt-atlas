import Akita.TriangleMask

/-! I0691. The high residual digit supplies both a norm guard
and a bound on the unknown exact scale. -/
namespace Akita.CoarseMoment
open Finset RatioDirection RatioAngle
variable {I : Type} [Fintype I]

def moment (h u : I → ℤ) (K A : ℤ) :=
  K*(RatioDirection.norm h-A) + ∑ i, u i*h i

def D (h : I → ℤ) (A : ℤ) := A+RatioDirection.norm h

def cells (x h u l : I → ℤ) (c B : ℤ) :=
  ∀ i, x i=c*h i+B*u i+l i

/--
id: F4830
from: [I0684, I0691, F4768, E04878]
keywords: [mixed moment, infinity bound, one norm, signed sum]

Bound the absolute inner product by a digit cap times the
actual integer mass of the direction.
-/
theorem mixed (h u : I → ℤ) (U : ℤ) (bound : ∀ i, |u i| ≤ U) :
    |∑ i, u i*h i| ≤ U*mass h := by
  rw [mass,mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (bound i) (abs_nonneg _)

/--
id: F4831
from: [I0525, I0684, I0691, F4768, F4830, E04878, E04883]
keywords: [implicit energy, signed moment, integral slack, no norm claim]

An already lifted coarse moment strictly shorter than K forces the
same closed energy bound as exact normalization, before using X.
-/
theorem budget (h u : I → ℤ) (A K U T : ℤ) (hk : 0 < K) (uk : U ≤ K) (tk : T < K)
    (hu : ∀ i, |u i| ≤ U) (ht : |moment h u K A| ≤ T) :
    |RatioDirection.norm h-A| ≤ mass h := by
  have pos : 0 ≤ mass h := sum_nonneg fun _ _ => abs_nonneg _
  have b := (mixed h u U hu).trans (mul_le_mul_of_nonneg_right uk pos)
  have a : K * |RatioDirection.norm h-A| ≤ T+K*mass h := by
    rw [← abs_of_pos hk,← abs_mul,abs_of_pos hk]
    have eq : K*(RatioDirection.norm h-A) =
        moment h u K A-(∑ i, u i*h i) := by unfold moment; ring
    rw [eq]
    exact (abs_sub _ _).trans (add_le_add ht b)
  by_contra! bad
  have gap := mul_le_mul_of_nonneg_left
    (show mass h+1 ≤ |RatioDirection.norm h-A| by omega) hk.le
  linarith only [gap,a,tk]

/--
id: F4832
from: [I0608, I0684, I0687, I0689, I0691, F4091, F4109, F4805, F4812, E04878]
keywords: [absolute mass, integer chord, uniform capacity, norm guard]

A public chord controls the mass, including at the closed endpoint.
It depends on the target energy and width alone.
-/
theorem massBound (h : I → ℤ) (A b W : ℤ) (hb : 0 < b)
    (limit : A+Fintype.card I*b*(b+1) < 2*b*(W+1))
    (ok : |RatioDirection.norm h-A| ≤ mass h) : mass h ≤ W := by
  classical
  have v := TriangleMask.bound univ (RatioSupport.mag h) b
  rw [RatioSupport.triangular] at v
  simp only [TriangleMask.chord,TriangleMask.mark,RatioSupport.dot,RatioSupport.mag,
    mem_univ,ite_true,mul_one,card_univ,RatioShell.lower,RatioShell.S,RatioShell.L,
    one_mul,one_pow] at v
  rw [show RatioGrid.out (fun _ => 1) h=h by funext i; exact one_mul _] at v
  by_contra! bad
  have above := mul_le_mul_of_nonneg_left (show W+1 ≤ mass h by omega) hb.le
  unfold mass at ok above
  linarith only [v,limit,above,(abs_le.mp ok).2]

/--
id: F4833
from: [I0529, I0657, I0684, I0691, F4503, F4765, E04878, E04883]
keywords: [centered numerator, low residual, implicit denominator, exact decomposition]

The true numerator relative to c has only three contributions.
The long X disappears from this expression.
-/
theorem identity (x h u l : I → ℤ) (A c B K : ℤ) (rep : cells x h u l c B) :
    num x h-c*D h A = 2*B*moment h u K A+
      (c-2*B*K)*(RatioDirection.norm h-A)+2*∑ i, l i*h i := by
  have eq : num x h=2*c*RatioDirection.norm h+2*B*(∑ i, u i*h i)+2*∑ i, l i*h i := by
    simp only [num,RatioDirection.norm,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [rep]; ring
  rw [eq]
  unfold D moment
  ring

/--
id: F4834
from: [I0691, F4830, F4833, E04878, E04883]
keywords: [scale difference, certified margin, unknown denominator, interior normalization]

The actual ratio lies within g of the center. The computation
needs only a low-digit cap and the lifted short moment.
-/
theorem offset (x h u l : I → ℤ) (A c B K V W T g : ℤ)
    (hb : 0 < B) (hv : 0 ≤ V) (hg : 0 ≤ g)
    (rep : cells x h u l c B) (low : ∀ i, |l i| ≤ V)
    (ht : |moment h u K A| ≤ T)
    (bd : |RatioDirection.norm h-A| ≤ mass h) (cost : mass h ≤ W)
    (space : 2*B*T+(|c-2*B*K|+2*V)*W ≤ g*(2*A-W)) :
    |num x h-c*D h A| ≤ g*D h A := by
  have en := bd.trans cost
  have le : 2*A-W ≤ D h A := by unfold D; linarith only [(abs_le.mp en).1]
  have lc := (mixed h l V low).trans (mul_le_mul_of_nonneg_left cost hv)
  rw [identity _ _ _ _ _ _ _ K rep]
  apply le_trans (abs_add_le _ _)
  apply le_trans (add_le_add (abs_add_le _ _) (le_refl _))
  rw [abs_mul,abs_mul (c-2*B*K),abs_mul (2:ℤ) (∑ i, l i*h i),abs_of_pos (show 0 < 2*B by positivity),
    abs_of_pos (by decide : (0:ℤ)<2)]
  linarith only [mul_le_mul_of_nonneg_left ht (show 0 ≤ 2*B by positivity),
    mul_le_mul_of_nonneg_left en (abs_nonneg (c-2*B*K)),lc,space,
    mul_le_mul_of_nonneg_left le hg]

end Akita.CoarseMoment
