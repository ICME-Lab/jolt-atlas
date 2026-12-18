import Akita.JointPacket

/-! I0712. A positive predecessor can keep a given subset of
the current coordinates exactly up to an additive price. -/
namespace Akita.KeepPrice
open Finset RatioDirection RatioBracket
open RadiusCrossing (rn nearest)
variable {I : Type} [Fintype I]

def value (x a z : ℤ) := z*(2*x-a*z)
def cost (x a k z : ℤ) := value x a k-value x a z
def forced (x h : I → ℤ) (R a : ℤ) :=
  ∀ z : I → ℤ, 0<score x z R a → ∀ i, z i≠h i

/--
id: F5274
from: [I0521, I0712, F3039, F3498, E05081]
keywords: [rounded maximum, single coordinate, score drop, integer margin]

The distance from a cell boundary gives a lower bound on the
loss of every different integer choice.
-/
theorem margin (x a k z b : ℤ) (ha : 0<a) (hb : 0≤b) (gap : |2*(x-a*k)|+b≤a)
    (ne : z≠k) : b≤cost x a k z := by
  let t := z-k
  have one : 1≤|t| := by
    have hp : 0 < |t| := abs_pos.mpr (sub_ne_zero.mpr ne)
    omega
  have sq : |t|≤t^2 := by
    have e := mul_le_mul_of_nonneg_right one (abs_nonneg t)
    rw [one_mul,← pow_two,sq_abs] at e
    exact e
  have mixt : 2*(x-a*k)*t≤(a-b)*|t| := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (by omega) (abs_nonneg t)
  have e : cost x a k z=a*t^2-2*(x-a*k)*t := by unfold cost value t; ring
  rw [e]
  linarith only [mixt,mul_le_mul_of_nonneg_left sq ha.le,mul_le_mul_of_nonneg_left one hb]

/--
id: F5275
from: [I0712, F3039, F3498, F5274, E05081]
keywords: [nearest integer, nonnegative price, ties]

The canonical predecessor has no negative coordinate prices.
-/
theorem nonneg (x a k z : ℤ) (ha : 0<a) (best : rn x a=k) :
    0≤cost x a k z := by
  by_cases e : z=k
  · simp [cost,e]
  have t := (nearest x a k ha).mp best
  exact margin x a k z 0 ha le_rfl (by rw [add_zero,abs_le]; omega) e

/--
id: F5276
from: [I0705, I0712, F5125, E05081]
keywords: [additive score difference, coordinate cost, exact decomposition]

Every change of the score is a sum of coordinate costs.
-/
theorem diff (x k z : I → ℤ) (R a : ℤ) :
    score x k R a-score x z R a=∑ i, cost (x i) a (k i) (z i) := by
  have e (w : I → ℤ) : score x w R a=(∑ i, value (x i) a (w i))-a*R^2 := by
    unfold score num den RatioDirection.norm
    rw [add_comm (R^2),mul_add,← sub_sub,mul_sum,mul_sum,← sum_sub_distrib]
    congr 1
    apply sum_congr rfl
    intro i _
    unfold value
    ring
  rw [e k,e z,sub_sub_sub_cancel_right,← sum_sub_distrib]
  rfl

/--
id: F5277
from: [I0521, I0705, I0712, F5275, F5276, E05081]
keywords: [subset retention, exact minimum price, positive predecessor, coordinate repair]

The exact price of keeping a subset equal to the current direction
is the sum of its prices at the nearest predecessor.
-/
theorem keep (x h k : I → ℤ) (R a : ℤ) (ha : 0<a) (best : code x a 1=k) (s : Finset I) :
    (∃ z, 0<score x z R a ∧ ∀ i ∈ s, z i=h i) ↔
    (∑ i ∈ s, cost (x i) a (k i) (h i))<score x k R a := by
  classical
  constructor
  · rintro ⟨z,pos,eq⟩
    have t : ∀ i, 0≤cost (x i) a (k i) (z i) := by
      intro i
      apply nonneg _ _ _ _ ha
      simpa [code] using congrFun best i
    calc
      _ = ∑ i ∈ s, cost (x i) a (k i) (z i) :=
        sum_congr rfl fun i hi => by rw [eq i hi]
      _ ≤ ∑ i, cost (x i) a (k i) (z i) :=
        sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => t i
      _ < _ := by rw [← diff x k z R a]; omega
  · intro small
    let z (i : I) := if i ∈ s then h i else k i
    refine ⟨z,?_,fun i hi => if_pos hi⟩
    have e := diff x k z R a
    have v (i : I) : cost (x i) a (k i) (z i) =
        if i ∈ s then cost (x i) a (k i) (h i) else 0 := by
      by_cases t : i ∈ s <;> simp [z,t,cost]
    simp only [v,← sum_filter,filter_mem_eq_inter,univ_inter] at e
    omega

/--
id: F5278
from: [I0712, F5277, E05081]
keywords: [forced changes, all coordinates, strict improvement]

Every coordinate must change exactly when each price alone
exhausts the full positive score.
-/
theorem allNew (x h k : I → ℤ) (R a : ℤ) (ha : 0<a) (best : code x a 1=k) :
    forced x h R a ↔ ∀ i, score x k R a≤cost (x i) a (k i) (h i) := by
  classical
  have e (i : I) : (∃ z, 0<score x z R a ∧ z i=h i) ↔
      cost (x i) a (k i) (h i)<score x k R a := by
    simpa using keep x h k R a ha best {i}
  constructor
  · intro need i
    by_contra! lt
    obtain ⟨z,pos,eq⟩ := (e i).mpr lt
    exact need z pos i eq
  · intro h z pos i eq
    exact not_lt.mpr (h i) ((e i).mp ⟨z,pos,eq⟩)

/--
id: F5279
from: [I0712, F5274, F5276, E05081]
keywords: [positive predecessor, uniqueness, strict boundary margin, additive cost]

If the whole score fits within every cell margin, then a positive
predecessor has no freedom even on one coordinate.
-/
theorem unique (x k : I → ℤ) (R a : ℤ) (ha : 0<a) (pos : 0<score x k R a)
    (gap : ∀ i, |2*(x i-a*k i)|+score x k R a≤a) (z : I → ℤ)
    (ok : 0<score x z R a) : z=k := by
  have t (i : I) (ne : z i≠k i) : score x k R a≤cost (x i) a (k i) (z i) :=
    margin _ _ _ _ _ ha pos.le (gap i) ne
  have u (i : I) : 0≤cost (x i) a (k i) (z i) := by
    by_cases eq : z i=k i
    · simp [cost,eq]
    exact pos.le.trans (t i eq)
  funext i
  by_contra ne
  have e := (t i ne).trans (single_le_sum (f:=fun j => cost (x j) a (k j) (z j))
    (fun j _ => u j) (mem_univ i))
  rw [← diff x k z R a] at e
  omega

end Akita.KeepPrice
