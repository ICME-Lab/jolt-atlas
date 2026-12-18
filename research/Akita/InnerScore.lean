import Akita.NearTable

/-! I0698. Summing signed local comparisons forces an independent
direction cap. No distribution or scale window is assumed. -/
namespace Akita.InnerScore
open Finset NearComparison
open RatioDirection (num den)
variable {I : Type} [Fintype I]

def gain (a b x h : ℤ) := 2*b*x*h-a*h^2
def cells (x h : I → ℤ) (a b E : ℤ) := ∀ i, edges a E (h i) (b*x i-a*h i)

/--
id: F4967
from: [I0684, I0687, I0696, I0698, F4755, F4793, F4894, F4903, E04943, E04944]
keywords: [local gain, toward zero, signed nearest, integer lower bound]

A positive error selects the tie toward zero. At every nonzero
output this saves at least one whole unit in the signed margin.
-/
theorem margin (a b x h E : ℤ) (ok : edges a E h (b*x-a*h)) :
    a*(h^2-|h|) ≤ gain a b x h ∧
    (0 < E → a*(h^2-|h|)+|h| ≤ gain a b x h) := by
  rw [edges,(NearTable.bits E h).1,(NearTable.bits E h).2] at ok
  unfold gain
  rcases lt_trichotomy h 0 with neg|rfl|pos
  · rw [abs_of_neg neg]
    constructor
    · linarith only [mul_le_mul_of_nonpos_right
        (show 2*(b*x-a*h) ≤ a by omega) neg.le]
    · intro ep
      linarith only [mul_le_mul_of_nonpos_right
        (show 2*(b*x-a*h) ≤ a-1 by omega) neg.le]
  · simp
  · rw [abs_of_pos pos]
    constructor
    · linarith only [mul_le_mul_of_nonneg_right
        (show -a ≤ 2*(b*x-a*h) by omega) pos.le]
    · intro ep
      linarith only [mul_le_mul_of_nonneg_right
        (show -a+1 ≤ 2*(b*x-a*h) by omega) pos.le]

/--
id: F4968
from: [I0687, I0698, F4795, F4967, E04853, E04944]
keywords: [quadratic excess, absolute value, integer coordinate, monotonicity]

The excess is nonnegative on integers. Above a given radius,
one coordinate alone consumes at least R²+R of the excess.
-/
theorem excess (h : ℤ) :
    0 ≤ h^2-|h| ∧ ∀ R : ℤ, 0 ≤ R → R < |h| → R^2+R ≤ h^2-|h| := by
  rw [← sq_abs]
  have nn := abs_nonneg h
  constructor
  · rcases eq_or_lt_of_le nn with z|pos
    · rw [← z]; norm_num
    · nlinarith only [mul_nonneg nn (show 0 ≤ |h|-1 by omega)]
  · intro R hr big
    nlinarith only [mul_nonneg (show 0 ≤ |h|-1-R by omega) (add_nonneg nn hr)]

/--
id: F4969
from: [I0684, I0687, I0698, F4755, F4765, F4794, F4967, E04943]
keywords: [short score, signed error, additive decomposition, lifted moments]

The total gain is the target score plus exactly the signed error.
-/
theorem total (x h : I → ℤ) (a b R E : ℤ) (eq : E=b*num x h-a*den R h) :
    ∑ i, gain a b (x i) (h i)=a*R^2+E := by
  rw [eq]
  unfold gain num den RatioDirection.norm
  rw [sum_sub_distrib,← mul_sum,show (∑ i, 2*b*x i*h i)=2*b*∑ i, x i*h i by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring]
  ring

/--
id: F4970
from: [I0684, I0687, I0698, F4760, F4795, F4967, F4968, F4969, E04943, E04944]
keywords: [single coordinate, quadratic envelope, energy charge, aggregate error]

Charge a single output its quadratic excess, and for positive
error also reserve the energy of every other coordinate.
-/
theorem single (x h : I → ℤ) (a b R E : ℤ) (ha : 0<a)
    (eq : E=b*num x h-a*den R h) (all : cells x h a b E) (i : I) :
    gain a b (x i) (h i) ≤ a*R^2+E ∧
    (0<E → (a-1)*((h i)^2-|h i|)+RatioDirection.norm h ≤ a*R^2+E) := by
  have lo (j : I) := margin _ _ _ _ _ (all j)
  rw [← total x h a b R E eq]
  constructor
  · exact single_le_sum (f:=fun j => gain a b (x j) (h j))
      (fun j _ => (mul_nonneg ha.le (excess (h j)).1).trans (lo j).1) (mem_univ i)
  · intro ep
    have t (j : I) : (a-1)*((h j)^2-|h j|) ≤ gain a b (x j) (h j)-(h j)^2 := by
      linarith only [(lo j).2 ep]
    have d := single_le_sum (f:=fun j => gain a b (x j) (h j)-(h j)^2)
      (fun j _ => (mul_nonneg (show 0 ≤ a-1 by omega) (excess (h j)).1).trans (t j))
      (mem_univ i)
    rw [sum_sub_distrib] at d
    exact (le_sub_iff_add_le.mp ((t i).trans d))

/--
id: F4971
from: [I0684, I0696, I0698, F4761, F4894, F4967, F4968, F4970, E04943, E04944]
keywords: [radius certificate, sharp order, signed short comparison, unrestricted dimension]

Order R+1 already enforces the direction box, before transferring
any rounding decisions. This part includes R=1.
-/
theorem bound (x h : I → ℤ) (a b R E : ℤ) (ha : 0<a) (hr : 0<R)
    (eq : E=b*num x h-a*den R h) (all : cells x h a b E)
    (fit : (R+1)*|E|<den R h) : RatioBox.bounded h R := by
  intro i
  by_contra! big
  have t := (excess (h i)).2 R hr.le big
  have h1 := mul_le_mul_of_nonneg_left t ha.le
  have h2 := mul_le_mul_of_nonneg_left t (show 0 ≤ a-1 by omega)
  obtain ⟨one,many⟩ := single x h a b R E ha eq all i
  obtain ⟨l,u⟩ := margin _ _ _ _ _ (all i)
  have ep : 0 < E := by linarith only [one,l,h1,mul_pos ha hr]
  have step : 2*R+1 ≤ E := by
    linarith only [one,u ep,h1,show R+1 ≤ |h i| by omega,
      mul_le_mul_of_nonneg_right (show 1 ≤ a by omega) hr.le]
  rw [abs_of_pos ep,den] at fit
  linarith only [fit,many ep,h2,mul_le_mul_of_nonneg_left step hr.le,hr,
    mul_le_mul_of_nonneg_right (show 1 ≤ a by omega) hr.le]

/--
id: F4972
from: [I0684, I0696, I0698, F4894, F4971, E04943, E04944]
keywords: [radius obstruction, scalar row, smaller order, sharpness]

A single value R+1 satisfies every short edge with unit scale,
and passes the strict test at order R while exceeding the cap.
-/
theorem sharp (R : ℤ) (hr : 0<R) :
    let x := fun _ : Unit => R+1
    let E := num x x-den R x
    cells x x 1 1 E ∧ R*|E| < den R x ∧ ¬RatioBox.bounded x R := by
  intro x E
  have e : E=2*R+1 := by simp [E,x,num,den,RatioDirection.norm]; ring
  refine ⟨fun i => ?_,?_,fun cap => ?_⟩
  · unfold edges; simp
  · rw [e,abs_of_pos (by omega)]
    simp [den,x,RatioDirection.norm]
    linarith
  · have t := cap ()
    unfold x at t
    rw [abs_of_pos (by omega)] at t
    omega

end Akita.InnerScore
