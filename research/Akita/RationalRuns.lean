import Akita.CauchyTerminal

/-! I0616. A public reciprocal contraction evaluated in homogeneous
coordinates. The leaf table and every sampled value are unchanged. -/
namespace Akita.RationalRuns
open Finset
noncomputable section
variable {F : Type*} [Field F]

/--
id: F4184
from: [I0616, E04389]
keywords: [joint probe, affine poles, repeated pole, Cauchy contraction]

A line through two poles gives the affine combination of the
opposite reciprocal columns, including coinciding poles.
-/
theorem poles (a b t x : F) (ha : a-x ≠ 0) (hb : b-x ≠ 0) :
    (a + (b-a)*t-x) / ((a-x)*(b-x)) = t/(a-x) + (1-t)/(b-x) := by
  field_simp
  ring

/--
id: F4185
from: [I0616, E04389]
keywords: [conjugate, norm, nonzero denominator, live dictionary, pole]

The norm test with a field endomorphism detects the same poles,
independently of the weight and the probe numerator.
-/
theorem regular (σ : F →+* F) (a b x : F) :
    ((a-x)*(b-x))*σ ((a-x)*(b-x)) ≠ 0 ↔ a ≠ x ∧ b ≠ x := by
  rw [mul_ne_zero_iff, map_ne_zero_iff σ σ.injective]
  simp only [and_self, mul_ne_zero_iff, sub_ne_zero]

/--
id: F4186
from: [I0616, F4185, E04389]
keywords: [conjugate, weighted lookup, projective numerator, norm]

The projective numerator carries the equality weight. In a quadratic
extension take σ to be conjugation so the new denominator is a base scalar.
-/
theorem leaf (σ : F →+* F) (a b c x w : F) (ha : a ≠ x) (hb : b ≠ x) :
    let d := (a-x)*(b-x)
    d*σ d ≠ 0 ∧ w*(c-x)*σ d = (w*((c-x)/d))*(d*σ d) := by
  have ok := (regular σ a b x).mpr ⟨ha, hb⟩
  have hn := left_ne_zero_of_mul ok
  refine ⟨ok, ?_⟩
  dsimp
  rw [← mul_assoc, mul_assoc w ((c-x)/_), div_mul_cancel₀ _ hn]

def merge (p q : F × F) : F × F := (p.1*q.2 + q.1*p.2, p.2*q.2)

/--
id: F4187
from: [I0616, E04389]
keywords: [fraction merge, weighted sum, division free, zero test]

Combining two partial sums propagates every denominator test,
so a zero-weight pole cannot disappear during merging.
-/
theorem join (p q : F × F) (x y : F)
    (hp : p.1 = x*p.2) (hq : q.1 = y*q.2) :
    ((merge p q).2 ≠ 0 ↔ p.2 ≠ 0 ∧ q.2 ≠ 0) ∧
    (merge p q).1 = (x+y)*(merge p q).2 := by
  simp only [merge, mul_ne_zero_iff, hp, hq]
  exact ⟨trivial, by ring⟩

/--
id: F4188
from: [I0616, E04389]
keywords: [terminal equation, run labels, fraction, cross multiplication]

A cross product with the residual checks the mixed claim without
division. A zero mixing scalar gives the same equivalence.
-/
theorem terminal (u t w l z y : F) (ht : t ≠ 0) (hu : u = w*t) :
    (y-l)*t = z*u ↔ y = l + z*w := by
  rw [hu, ← mul_assoc, mul_left_inj' ht]
  constructor <;> intro h <;> linear_combination h

def Δ (f : F → F) (x : F) := f (x+1) - f x

/--
id: F4189
from: [I0616, E04389]
keywords: [cubic, forward difference, conjugate numerator, affine progression]

For x with a fixed offset in either alphabet, absorb the offset into
the constants. The third difference of the numerator is constant.
-/
theorem cubic (a b c x : F) :
    Δ (Δ (Δ (fun t => (c-t)*((a-t)*(b-t))))) x = -6 := by
  unfold Δ
  ring

/--
id: F4190
from: [I0616, E04389]
keywords: [quartic, forward difference, norm, affine progression]

The fourth difference of the denominator is constant. The roots from
the conjugate factor can include the conjugate of the offset.
-/
theorem quartic (a b c d x : F) :
    Δ (Δ (Δ (Δ (fun t => ((a-t)*(b-t))*((c-t)*(d-t)))))) x = 24 := by
  unfold Δ
  ring

/--
id: F4191
from: [I0616, E04389]
keywords: [public labels, run, equality vector, prefix sum]

A half-open run with one label needs only two endpoints.
-/
theorem run (w : ℕ → F) (l : F) (a b : ℕ) (hab : a ≤ b) :
    (∑ i ∈ Ico a b, w i * l) =
    ((∑ i ∈ range b, w i) - ∑ i ∈ range a, w i)*l := by
  rw [← sum_mul, sum_Ico_eq_sub _ hab]

end
end Akita.RationalRuns
