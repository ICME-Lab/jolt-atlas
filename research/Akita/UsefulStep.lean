import Akita.ExactPacket

/-! I0713. Support of optional improvements at a nearest cell. -/
namespace Akita.UsefulStep
open RatioDirection RatioBracket KeepPrice OutwardPair Finset
open RadiusCrossing (rn nearest)
variable {I : Type} [Fintype I]

def unsigned (x h d : ℤ) := x-d*h+d/2

/--
id: F5315
from: [I0712, I0713, F5275, F5276, F5301, E05104]
keywords: [optimal retention, coordinatewise gain, exact price, separable score]

Any maximizer at the retention price cannot lose against staying
put on even a single coordinate.
-/
theorem local_gain (x h k z : I → ℤ) (R a : ℤ) (ha : 0<a) (best : code x a 1=k)
    (s : Finset I) (fixed : ∀ i ∈ s, z i=h i)
    (eq : score x z R a=score x k R a-∑ i ∈ s, cost (x i) a (k i) (h i))
    (i : I) : 0≤cost (x i) a (z i) (h i) := by
  classical
  by_cases b : i ∈ s
  · simp [fixed i b,cost]
  have nn (j : I) (y : ℤ) : 0≤cost (x j) a (k j) y :=
    nonneg _ _ _ _ ha (by simpa [code] using congrFun best j)
  let g (j : I) := cost (x j) a (k j) (z j)
  have e : (∑ j ∈ s, g j)=∑ j ∈ s, cost (x j) a (k j) (h j) :=
    sum_congr rfl fun j hj => by simp [g,fixed j hj]
  have t : g i + ∑ j ∈ s, g j≤score x k R a-score x z R a := by
    rw [← sum_insert b,diff]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun j _ _ => nn j _
  rw [e,eq] at t
  have a0 : g i≤0 := by omega
  have c := nn i (h i)
  unfold g cost at a0
  unfold cost at c ⊢
  omega

/--
id: F5316
from: [I0705, I0713, F3039, E05102]
keywords: [unsigned remainder, nearest code, upward tie, full cell]

Translate the signed nearest rule into a half-open unsigned interval.
-/
theorem interval (x h d : ℤ) (hd : 0<d) :
    rn x d=h ↔ 0≤unsigned x h d ∧ unsigned x h d<d := by
  rw [nearest x d h hd]
  unfold unsigned
  omega

/--
id: F5317
from: [I0705, I0712, I0713, F5280, F5300, E05102, E05104]
keywords: [edge support, beneficial step, adjacent scale, tied alternative]

For any radius a nonlosing legal jump can use only a radius-wide edge
of the current rounding cell. This includes ties.
-/
theorem edge (x h k d R : ℤ) (ok : legal R h k)
    (gain : 0≤cost x (d-1) k h) :
    (k=h) ∨ (k=h-1 ∧ 1-R≤h ∧ unsigned x h d<R) ∨
      (k=h+1 ∧ h<R ∧ d-R≤unsigned x h d) := by
  obtain ⟨_,b,e⟩ := ok
  rw [abs_le] at b
  rcases e with e|⟨_,e⟩|⟨_,e⟩
  · exact .inl e
  · right; right
    refine ⟨e,by omega,?_⟩
    rw [e] at gain
    unfold cost value at gain
    have t : d-1≤2*(x-d*h)+2*h := by linarith only [gain]
    unfold unsigned
    omega
  · right; left
    refine ⟨e,by omega,?_⟩
    rw [e] at gain
    unfold cost value at gain
    have t : 2*(x-d*h)+2*h≤1-d := by linarith only [gain]
    unfold unsigned
    omega

/--
id: F5318
from: [I0705, I0713, F4760, F5125, E05097]
keywords: [axis constraint, radius endpoints, signed remainder, upper test]

At either boundary of the current direction the source can only
have a residual pointing inward.
-/
theorem inward (x h : I → ℤ) (d R : ℤ) (hr : 0<R) (hd : 0<d)
    (cur : code x d 1=h) (up : score x h R d≤0) (i : I) :
    (h i=R → unsigned (x i) (h i) d≤d/2) ∧
    (h i= -R → d/2≤unsigned (x i) (h i) d) := by
  have t := RatioBox.axis x R d 1 hr (fun z _ => ceiling _ _ _ _ hd cur up z) i
  rw [one_mul,abs_le,mul_comm R] at t
  unfold unsigned
  constructor
  · intro e; rw [e]; omega
  · intro e; rw [e,mul_neg]; omega

end Akita.UsefulStep
