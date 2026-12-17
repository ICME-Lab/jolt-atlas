import Akita.WideWords
import Akita.GapTails

/-! I0637. Integer scaling of a tied score comparison.
Only admissible domains can be compared. No physical capacity is inferred. -/
namespace Akita.ScaleCovariance
open Finset PolicyPrefix

/--
id: F4341
from: [I0637, F3777]
keywords: [signed floor, half open interval, negative scores, comparison cell]

Use the same half-open interval at either sign.
-/
theorem fiber (x b t : ℤ) (hb : 0 < b) :
    x/b = t ↔ t*b ≤ x ∧ x < (t+1)*b := by
  rw [← Int.le_ediv_iff_mul_le hb, ← Int.ediv_lt_iff_lt_mul hb]
  omega

/--
id: F4342
from: [I0637, F4341, F3777]
keywords: [exact scaling, rounded tie, even unit, fixed point]

If the divisor is even, exact enlargement preserves the selected
integer including the two half ties. Apply this to scores or queries.
-/
theorem rounded (x u a : ℤ) (hu : 0 < u) (ha : 0 < a) (even : u%2=0) :
    PolicyPrefix.round (a*u) (a*x) = PolicyPrefix.round u x := by
  have halve : a*u/2 = a*(u/2) := by
    have v : u=2*(u/2) := by omega
    apply (fiber _ _ _ (by decide)).mpr
    constructor <;> nlinarith only [congrArg (a*·) v, ha]
  unfold PolicyPrefix.round
  rw [halve,← mul_add]
  obtain ⟨h,k⟩ := (fiber (x+u/2) u _ hu).mp rfl
  apply (fiber _ _ _ (mul_pos ha hu)).mpr
  constructor
  · linarith only [mul_le_mul_of_nonneg_left h ha.le]
  · linarith only [mul_lt_mul_of_pos_left k ha]

/--
id: F4343
from: [I0637, F4342, E04561]
keywords: [tied embeddings, dot product, projection, rescaled certificate]

The raw product scales by both factors. The upper projection
scales only by the weight factor given the same coarse query.
-/
theorem projections {ι : Type*} (t : Finset ι) (w y c : ι → ℤ) (r e a d : ℤ) :
    (∑ i ∈ t, (a*w i)*(d*y i)) = a*d*∑ i ∈ t, w i*y i ∧
    (∑ i ∈ t, (a*w i)*c i)+e*(a*r) = a*((∑ i ∈ t, w i*c i)+e*r) := by
  constructor
  · rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  · rw [mul_add,mul_sum,show e*(a*r) = a*(e*r) by ring]
    congr 1
    exact sum_congr rfl fun _ _ => by ring

/--
id: F4344
from: [I0637, F4177, F4342]
keywords: [residual radius, ceiling norm, nearest step, quadratic test]

Every squared residual test is equivalent, so the least
admissible integer error radius remains available.
-/
theorem residual {ι : Type*} (t : Finset ι) (y c : ι → ℤ) (s e d : ℤ) (hd : 0<d) :
    (∑ i ∈ t, (d*y i-(d*s)*c i)^2) ≤ ((d*s)*e)^2 ↔
      (∑ i ∈ t, (y i-s*c i)^2) ≤ (s*e)^2 := by
  have eq : (∑ i ∈ t, (d*y i-(d*s)*c i)^2) = d^2*∑ i ∈ t, (y i-s*c i)^2 := by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [eq,mul_assoc d s e,mul_pow]
  exact mul_le_mul_iff_right₀ (by positivity : (0:ℤ)<d^2)

/--
id: F4345
from: [I0637, F3777, F4341, F4342]
keywords: [strict cutoff, last leader, rounding threshold, inclusive upper bound]

The cutoff is one less than the scaled left endpoint of the cell.
-/
theorem cutoff (z u a : ℤ) (even : u%2=0) :
    z*(a*u)-a*u/2-1 = a*((z*u-u/2-1)+1)-1 := by
  have halve : a*u/2 = a*(u/2) := by
    have v : u=2*(u/2) := by omega
    apply (fiber _ _ _ (by decide)).mpr
    constructor <;> linarith only [congrArg (a*·) v]
  rw [halve]
  ring

/--
id: F4346
from: [I0637, F4341, F4345, F4241]
keywords: [floor division, scale cell, step histogram, negative ceiling]

The envelope for the new quotient is exactly one coarse cell
wide. This also holds after subtracting a scaled raw score.
-/
theorem quotient (x s a d : ℤ) (hs : 0<s) (ha : 0<a) (hd : 0<d) :
    let y := (a*d*(x+1)-1)/(d*s)
    a*(x/s) ≤ y ∧ y < a*(x/s+1) := by
  dsimp only
  rw [Int.le_ediv_iff_mul_le (mul_pos hd hs),Int.ediv_lt_iff_lt_mul (mul_pos hd hs)]
  obtain ⟨h,k⟩ := (fiber x s _ hs).mp rfl
  have t := mul_pos ha hd
  constructor
  · linarith only [mul_le_mul_of_nonneg_left h t.le,t]
  · have e : x+1 ≤ (x/s+1)*s := by omega
    linarith only [mul_le_mul_of_nonneg_left e t.le]

/--
id: F4347
from: [I0637, F4241, F4242, F4346]
keywords: [forecast cost, two tails, grid step, zero radius, strict deficit]

Either histogram threshold is preserved at every fixed step,
including the degenerate zero-radius threshold.
-/
theorem forecast (x s c a d : ℤ) (hs : 0<s) (ha : 0<a) (hd : 0<d) :
    a*c ≤ (a*d*(x+1)-1)/(d*s) ↔ c ≤ x/s := by
  obtain ⟨h,k⟩ := quotient x s a d hs ha hd
  constructor
  · intro e
    by_contra q
    have u : x/s+1 ≤ c := by omega
    exact (not_le.mpr k) ((mul_le_mul_of_nonneg_left u ha.le).trans e)
  · exact fun e => (mul_le_mul_of_nonneg_left e ha.le).trans h

/--
id: F4348
from: [I0637, F4318, F4341, F4346]
keywords: [signed high digit, low base, perturbation interval, stability margin]

An arbitrary displacement change retains the coarse signed digit
exactly inside this computable interval. Both inequalities are sharp.
-/
theorem robust (x B a δ : ℤ) (hb : 0<B) (ha : 0<a) :
    (a*x+δ)/(a*B) = x/B ↔ -(a*(x%B)) ≤ δ ∧ δ < a*(B-x%B) := by
  rw [fiber _ _ _ (mul_pos ha hb)]
  have h := congrArg (a*·) (Int.emod_add_mul_ediv x B)
  constructor
  · rintro ⟨l,u⟩
    constructor <;> linarith only [l,u,h]
  · rintro ⟨l,u⟩
    constructor <;> linarith only [l,u,h]

/--
id: F4349
from: [I0637, F4348, F4204]
keywords: [sparse high digit, shifted ceiling, exact scaling, common residue]

Replacing a ceiling by any representative in its refined cell
preserves the high digit for every simultaneous candidate.
-/
theorem digit (p L y B a : ℤ) (hb : 0<B) (ha : 0<a)
    (lo : a*L ≤ y) (hi : y < a*(L+1)) :
    (y-a*p)/(a*B) = (L-p)/B := by
  rw [show y-a*p = a*(L-p)+(y-a*L) by ring,robust _ _ _ _ hb ha]
  have h := Int.emod_nonneg (L-p) hb.ne'
  have u : 1 ≤ B-(L-p)%B := by have := Int.emod_lt_of_pos (L-p) hb; omega
  constructor
  · linarith only [lo,mul_nonneg ha.le h]
  · linarith only [hi,mul_le_mul_of_nonneg_left u ha.le]

/--
id: F4350
from: [I0637, F4346, F4349]
keywords: [admissible ceiling, negative cutoff, interval refinement, lower endpoint]

Lift a feasible ceiling. At the top take the actual refined cutoff.
-/
theorem lift (F G a L : ℤ) (ha : 0<a) (lo : a*F ≤ G) (hi : G < a*(F+1))
    (h : min 0 F ≤ L ∧ L ≤ F) :
    ∃ y, (min 0 G ≤ y ∧ y ≤ G) ∧ a*L ≤ y ∧ y < a*(L+1) := by
  by_cases top : L=F
  · subst L
    exact ⟨G,⟨min_le_right _ _, le_rfl⟩,lo,hi⟩
  · have l : 0 ≤ L := by omega
    exact ⟨a*L,⟨(min_le_left _ _).trans (mul_nonneg ha.le l),
      (mul_le_mul_of_nonneg_left h.2 ha.le).trans lo⟩,le_rfl,by linarith⟩

/--
id: F4351
from: [I0637, F4341, F4346, F4349]
keywords: [admissible ceiling, negative cutoff, floor projection]

Every feasible refined ceiling projects back into the original interval.
-/
theorem lower (F G a y : ℤ) (ha : 0<a) (lo : a*F ≤ G) (hi : G < a*(F+1))
    (h : min 0 G ≤ y ∧ y ≤ G) :
    min 0 F ≤ y/a ∧ y/a ≤ F := by
  have l : a*min 0 F ≤ y := by
    refine le_trans (le_min ?_ ?_) h.1
    · exact mul_nonpos_of_nonneg_of_nonpos ha.le (min_le_left _ _)
    · exact (mul_le_mul_of_nonneg_left (min_le_right _ _) ha.le).trans lo
  have u : y/a < F+1 := (Int.ediv_lt_iff_lt_mul ha).mpr (by linarith [h.2])
  exact ⟨(Int.le_ediv_iff_mul_le ha).mpr (by rwa [mul_comm]),by omega⟩

/--
id: F4352
from: [I0637, F4205, F4341, F4346, F4349, F4350, F4351]
keywords: [high digit vector, optimal ceiling, vocabulary support, list bytes]

The entire set of attainable signed high vectors agrees. Any cost
depending only on this vector and fixed leader IDs has the same minima.
-/
theorem attainable {ι : Type*} (p z : ι → ℤ) (B F G a : ℤ)
    (hb : 0<B) (ha : 0<a) (lo : a*F ≤ G) (hi : G < a*(F+1)) :
    (∃ L, (min 0 F ≤ L ∧ L ≤ F) ∧ ∀ i, (L-p i)/B = z i) ↔
    (∃ y, (min 0 G ≤ y ∧ y ≤ G) ∧ ∀ i, (y-a*p i)/(a*B) = z i) := by
  constructor
  · rintro ⟨L,h,w⟩
    obtain ⟨y,v,l,u⟩ := lift F G a L ha lo hi h
    exact ⟨y,v,fun i => (digit (p i) L y B a hb ha l u).trans (w i)⟩
  · rintro ⟨y,h,w⟩
    obtain ⟨l,u⟩ := (fiber y a _ ha).mp rfl
    rw [mul_comm _ a] at l u
    exact ⟨y/a,lower F G a y ha lo hi h,fun i =>
      (digit (p i) (y/a) y B a hb ha l u).symm.trans (w i)⟩

end Akita.ScaleCovariance
