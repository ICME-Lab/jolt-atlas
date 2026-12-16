import Akita.DigitAxis
import Mathlib.Data.Real.Basic

/-! I0407. The residual after a fixed number of signed radix units.
The target can be any real number, including a scaled BF16 value. -/
namespace Akita.GreedyRadius
noncomputable section

def mass (a b c : ℤ) := |a|+|b|+|c|
def val (a b c : ℤ) := a + 24*b + 576*c
def step (x : ℝ) := min |x| (min (|abs x - 1|) (min (|abs x - 24|) (|abs x - 576|)))
def rem (x : ℝ) : ℕ → ℝ
  | 0 => |x|
  | n+1 => step (rem x n)
def gain (x : ℝ) (n : ℕ) := (rem x n)^2 - (rem x (n+1))^2

/--
id: F2719
from: [I0407, F2156, E02817, E02818]
keywords: [nearest signed power, residual, Lipschitz, low-bit quantization]

Distance to the signed atom set including zero is nonexpansive. -/
theorem stable (x y : ℝ) : |step x-step y| ≤ |x-y| := by
  have atom (a : ℝ) : |abs (abs x - a) - abs (abs y - a)| ≤ |x-y| := by
    apply (abs_abs_sub_abs_le_abs_sub ..).trans
    rw [sub_sub_sub_cancel_right]
    exact abs_abs_sub_abs_le_abs_sub x y
  unfold step
  apply (abs_min_sub_min_le_max ..).trans
  refine max_le (abs_abs_sub_abs_le_abs_sub ..) ?_
  apply (abs_min_sub_min_le_max ..).trans
  refine max_le (atom 1) ?_
  exact (abs_min_sub_min_le_max ..).trans (max_le (atom 24) (atom 576))

/--
id: F2720
from: [I0407, F2719, E02817]
keywords: [iteration, nonexpansive map, scalar quantization, lower bound]

Any code sent to zero in n steps gives a lower bound on its
distance from x by applying the same steps to x. -/
theorem lower (x y : ℝ) (n : ℕ) (zero : rem y n = 0) : rem x n ≤ |x-y| := by
  have h (t : ℕ) : |rem x t-rem y t| ≤ |x-y| := by
    induction t with
    | zero => exact abs_abs_sub_abs_le_abs_sub ..
    | succ t ih => exact (stable _ _).trans ih
  have e := h n
  rw [zero,sub_zero] at e
  exact (le_abs_self _).trans e

/--
id: F2721
from: [I0407, F2719, E02817]
keywords: [signed unit, greedy step, real residual, signed expansion]

There is a signed atom attaining the next error. -/
theorem one (x : ℝ) : ∃ a b c, mass a b c ≤ 1 ∧ step x = |x-(val a b c:ℝ)| := by
  have pos (y : ℝ) (hy : 0 ≤ y) :
      ∃ a b c, mass a b c ≤ 1 ∧ step y = |y-(val a b c:ℝ)| := by
    unfold step
    rw [abs_of_nonneg hy]
    rcases min_choice y (min (|y-1|) (min (|y-24|) (|y-576|))) with h | h <;> rw [h]
    · exact ⟨0,0,0,by norm_num [mass],by simp [val,abs_of_nonneg hy]⟩
    rcases min_choice (|y-1|) (min (|y-24|) (|y-576|)) with e | e <;> rw [e]
    · exact ⟨1,0,0,by norm_num [mass],by norm_num [val]⟩
    rcases min_choice (|y-24|) (|y-576|) with f | f <;> rw [f]
    · exact ⟨0,1,0,by norm_num [mass],by norm_num [val]⟩
    · exact ⟨0,0,1,by norm_num [mass],by norm_num [val]⟩
  rcases le_total 0 x with h | h
  · exact pos x h
  obtain ⟨a,b,c,w,e⟩ := pos (-x) (by linarith)
  refine ⟨-a,-b,-c,by simpa only [mass,abs_neg] using w,?_⟩
  rw [show step x = step (-x) by simp [step],e,
    show val (-a) (-b) (-c) = -val a b c by unfold val; ring, Int.cast_neg,
    show -x-(val a b c:ℝ) = -(x- -(val a b c:ℝ)) by ring,abs_neg]

/--
id: F2722
from: [I0407, F2721, E02817, E02818]
keywords: [signed expansion, admissible mass, integer reconstruction]

The n-step error is attained within a mass budget of n.
Cancellation may only reduce the cost. -/
theorem achieve (x : ℝ) (n : ℕ) :
    ∃ a b c, mass a b c ≤ n ∧ rem x n = |x-(val a b c:ℝ)| := by
  induction n with
  | zero => exact ⟨0,0,0,by norm_num [mass],by simp [rem,val]⟩
  | succ n ih =>
    obtain ⟨a,b,c,h,e⟩ := ih
    obtain ⟨r,s,t,h',e'⟩ := one (x-(val a b c:ℝ))
    refine ⟨a+r,b+s,c+t,?_,?_⟩
    · unfold mass at *
      have h₀ := abs_add_le a r
      have h₁ := abs_add_le b s
      have h₂ := abs_add_le c t
      omega
    rw [rem,e,show ∀ z, step |z| = step z from fun z => by simp [step],e',
      show val (a+r) (b+s) (c+t) = val a b c + val r s t by unfold val; ring,
      Int.cast_add,sub_add_eq_sub_sub]

/--
id: F2723
from: [I0407, F2719, E02817]
keywords: [diminishing returns, squared error, resource allocation, radix budget]

Every additional unit saves a nonnegative and decreasing
amount of squared error. -/
theorem diminishing (x : ℝ) (n : ℕ) : 0 ≤ gain x n ∧ gain x (n+1) ≤ gain x n := by
  have non (t : ℕ) : 0 ≤ rem x t := by
    cases t <;> simp only [rem,step] <;> positivity
  have down (t : ℕ) : rem x (t+1) ≤ rem x t := by
    rw [rem,step,abs_of_nonneg (non t)]
    exact min_le_left ..
  have h : rem x (n+1)-rem x (n+2) ≤ rem x n-rem x (n+1) := by
    have d := stable (rem x n) (rem x (n+1))
    rw [abs_of_nonneg (sub_nonneg.mpr (down n))] at d
    exact (le_abs_self _).trans d
  unfold gain
  rw [sq_sub_sq,sq_sub_sq]
  exact ⟨mul_nonneg (add_nonneg (non n) (non _)) (sub_nonneg.mpr (down n)),
    mul_le_mul (add_le_add (down n) (down (n+1))) h (sub_nonneg.mpr (down (n+1)))
      (add_nonneg (non n) (non _))⟩

end
end Akita.GreedyRadius
