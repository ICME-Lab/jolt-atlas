import Akita.BoundedDigits

/-! I0690. Round signed coordinates while controlling one weighted
integer read. A coordinate may use a neighboring value at a tie. -/
namespace Akita.BalancedDigits
open Finset BoundedDigits
variable {I : Type}

def dir (h : ℤ) : ℤ := if h < 0 then -1 else 1
def w (h : I → ℤ) (i : I) := |h i|
def enough [Fintype I] (h : I → ℤ) (D : ℤ) := gaps univ (w h) (fun _ => 1) D

/--
id: F4827
from: [I0267, I0690, F1737, E04882]
keywords: [two consecutive choices, upper endpoint, bounded rounding, inclusive interval]

Two adjacent integers inside the alphabet bracket the ideal
value even at the rightmost endpoint.
-/
theorem bracket (x p U : ℤ) (hp : 0 < p) (hu : 0 < U) (bd : |x| ≤ p*U) :
    ∃ b : ℤ, -U ≤ b ∧ b+1 ≤ U ∧ p*b ≤ x ∧ x ≤ p*(b+1) := by
  rcases (abs_le.mp bd).2.eq_or_lt with eq|lt
  · refine ⟨U-1,by omega,by omega,?_,?_⟩ <;> linarith only [eq,hp]
  · obtain ⟨b,⟨lo,hi⟩,left,right⟩ := (SharedDivisor.digit p (-U) U x hp).mpr
      ⟨by rw [mul_neg]; exact (abs_le.mp bd).1,lt⟩
    exact ⟨b,lo,by omega,by omega,by linarith only [right]⟩

/--
id: F4828
from: [I0690, F4826, E04879, E04881]
keywords: [uniform tolerance, arbitrary distribution, signed step, largest weight]

Half the largest magnitude rounded down always suffices, even
without any regularity in the distribution.
-/
theorem uniform [Fintype I] (h : I → ℤ) (H : ℤ) (bound : ∀ i, |h i| ≤ H) :
    enough h (H/2) := by
  intro i _ _
  have pos : 0 ≤ value (small univ (w h) i) (w h) (fun _ => 1) :=
    sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) zero_le_one
  have hi : w h i ≤ H := bound i
  omega

/--
id: F4829
from: [I0690, F4826, F4827, E04879, E04880, E04882]
keywords: [balanced rounding, signed weights, one integer constraint, full alphabet, exact correction]

Any ideal row in the box with one exact integer projection
admits a nearby integer row in the same box with residual at most D.
Each coordinate uses one of two bracketing words.
-/
theorem round [Fintype I] (h x : I → ℤ) (p T U D : ℤ)
    (hp : 0 < p) (hu : 0 < U) (nd : 0 ≤ D) (ok : enough h D)
    (bd : ∀ i, |x i| ≤ p*U) (balance : p*T=∑ i, h i*x i) :
    ∃ u : I → ℤ, (∀ i, |u i| ≤ U ∧ |p*u i-x i| ≤ p) ∧
      |T-∑ i, h i*u i| ≤ D := by
  let y := fun i => dir (h i)*x i
  have yb (i : I) : |y i| ≤ p*U := by
    unfold y dir
    split <;> simpa using bd i
  choose b low high bot top using fun i => bracket _ _ _ hp hu (yb i)
  have nz (i : I) : 0 ≤ w h i := abs_nonneg _
  have id (i : I) (r : ℤ) : w h i * (dir (h i)*r)=h i*r := by
    unfold w dir
    split
    · next n => rw [abs_of_neg n]; ring
    · next n => rw [abs_of_nonneg (not_lt.mp n),one_mul]
  have oriented : ∑ i, w h i*y i=p*T :=
    (sum_congr rfl fun i _ => id i (x i)).trans balance.symm
  have left : 0 ≤ T-value univ (w h) b := by
    apply sub_nonneg.mpr
    apply le_of_mul_le_mul_left _ hp
    rw [← oriented,value,mul_sum]
    exact sum_le_sum fun i _ => by
      rw [mul_left_comm]
      exact mul_le_mul_of_nonneg_left (bot i) (nz i)
  have right : T-value univ (w h) b ≤ value univ (w h) (fun _ => 1) := by
    rw [sub_le_iff_le_add]
    apply le_of_mul_le_mul_left _ hp
    rw [← oriented,value,value,← sum_add_distrib,mul_sum]
    refine sum_le_sum fun i _ => ?_
    linarith only [mul_le_mul_of_nonneg_left (top i) (nz i)]
  obtain ⟨z,range,near⟩ := (criterion univ (w h) (fun _ => 1) D nd nz
    (fun _ => zero_le_one)).mpr ok _ left right
  let u (i : I) := dir (h i)*(b i+z i)
  refine ⟨u,?_,?_⟩
  · intro i
    obtain ⟨a,c⟩ := range i (mem_univ i)
    change z i ≤ 1 at c
    have hi := high i
    have lo := low i
    have eb : |p*(b i+z i)-y i| ≤ p := by
      have v := mul_le_mul_of_nonneg_left c hp.le
      have k := mul_nonneg hp.le a
      rw [abs_le]
      constructor <;> linarith only [v,k,bot i,top i]
    have inRange : |b i+z i| ≤ U := abs_le.mpr ⟨by omega,by omega⟩
    unfold u
    unfold y at eb
    unfold dir at eb ⊢
    split
    · next hneg =>
        rw [if_pos hneg,neg_one_mul] at eb
        rw [neg_one_mul,abs_neg,mul_neg,show -(p*(b i+z i))-x i =
          -(p*(b i+z i)- -x i) by ring,abs_neg]
        exact ⟨inRange,eb⟩
    · next hpos =>
        rw [if_neg hpos,one_mul] at eb
        rw [one_mul]
        exact ⟨inRange,eb⟩
  · have val : (∑ i, h i*u i) = value univ (w h) b + value univ (w h) z := by
      rw [value,value,← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      have t : h i*dir (h i)=w h i := by
        unfold dir w
        split
        · next v => rw [abs_of_neg v]; ring
        · next v => rw [abs_of_nonneg (not_lt.mp v),mul_one]
      unfold u
      rw [← mul_assoc,t,mul_add]
    rw [val,← sub_sub]
    exact near

end Akita.BalancedDigits
