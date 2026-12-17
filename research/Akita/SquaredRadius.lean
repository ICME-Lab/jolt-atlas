import Akita.RegisteredRow

/-! I0608. Work directly with a squared normalization radius. The
width n and scale k are independent. All codes break half ties up. -/
namespace Akita.SquaredRadius
open Finset
open RadiusCrossing (rn nearest)
variable {n : ℕ}
abbrev Vec (n : ℕ) := Fin n → ℤ
def energy (x : Vec n) := ∑ i, (x i)^2
def l1 (x : Vec n) := ∑ i, |x i|
def dot (x y : Vec n) := ∑ i, x i*y i
def err (x h : Vec n) (d : ℤ) (i : Fin n) := x i-d*h i
def round (x : Vec n) (d : ℤ) (i : Fin n) := rn (x i) d
def score (x h : Vec n) (E A d : ℤ) := energy x+E-d^2*A-energy (err x h d)
def level (x : Vec n) (E A d : ℤ) := score x (round x d) E A d
def cross (x : Vec n) (E A a d : ℤ) :=
  level x E A d ≤ 0 ∧ ∃ h, 0 < score x h E A a

/--
id: F4085
from: [I0608]
keywords: [squared radius, centered dot product, energy cancellation, arbitrary width]

The norm of h and a centered mixed moment suffice to evaluate its
score at any divisor. No field representation of the raw energy is used.
-/
theorem centered (x h : Vec n) (E A a d : ℤ) :
    score x h E A a =
      2*a*(d*energy h + dot h (err x h d))-a^2*(energy h+A)+E := by
  have e : energy x-energy (err x h a) =
      2*a*(d*energy h+dot h (err x h d))-a^2*energy h := by
    simp only [energy,dot,err,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  unfold score
  linear_combination e

/--
id: F4086
from: [I0608, F3498, F4085]
keywords: [first crossing, nearest code, squared radius, predecessor]

A single strict lower witness at a positive predecessor excludes
every earlier positive divisor for any width.
-/
theorem first (x : Vec n) (E A a d : ℤ) (he : 0 ≤ E) (hr : 0 < A) (ha : 0 < a)
    (h : cross x E A a d) :
    level x E A d ≤ 0 ∧ ∀ t : ℤ, 0 < t → t ≤ a → 0 < level x E A t := by
  obtain ⟨ok,y,wit⟩ := h
  refine ⟨ok,?_⟩
  intro t ht le
  have optim : score x y E A t ≤ level x E A t :=
    sub_le_sub_left (sum_le_sum fun i _ => DiscreteRadius.best (x i) t (y i) ht) _
  apply lt_of_lt_of_le _ optim
  have en : 0 ≤ energy y := sum_nonneg fun _ _ => sq_nonneg _
  have pos := mul_nonneg (sub_nonneg.mpr le)
    (add_nonneg (mul_nonneg (mul_nonneg ht.le ha.le) (add_nonneg en hr.le)) he)
  have good := mul_pos ht wit
  rw [centered _ _ _ _ a 0] at good
  rw [centered _ _ _ _ t 0]
  apply pos_of_mul_pos_right _ ha.le
  linarith only [good,pos]

/--
id: F4087
from: [I0608, F3039]
keywords: [half-up rounding, squared error, discrete direction, width]

A row of n rounded coordinates loses at most n/4 squared units.
-/
theorem loss (x : Vec n) (d : ℤ) (hd : 0 < d) :
    4 * energy (err x (round x d) d) ≤ (n:ℤ)*d^2 := by
  have each (i : Fin n) : 4*err x (round x d) d i ^ 2 ≤ d^2 := by
    have t := (nearest (x i) d _ hd).mp rfl
    have u : |2*err x (round x d) d i| ≤ d := by
      rw [abs_le]
      exact ⟨t.1,t.2.le⟩
    have v := pow_le_pow_left₀ (abs_nonneg _) u 2
    rw [sq_abs] at v
    linarith only [v]
  have s := sum_le_sum (s:=univ) fun i _ => each i
  simpa only [energy,← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] using s

/--
id: F4088
from: [I0608, F4087]
keywords: [dyadic ladder, adjacent candidates, squared radius, nonsquare width]

A scale at least 256 suffices for the spacing test when A = n k².
Given the lower bracket and its neighbors only two candidate
scores can be needed, even if A has no integer square root.
-/
theorem choose (x : Vec n) (E A a b d : ℤ) (ha : 0 < a) (ab : a < b) (bd : b < d)
    (step : d ≤ 131072*(d-b)) (hr : 32768*(n:ℤ) ≤ A)
    (lo : a^2*(4*A+n) < 4*(energy x+E)) (hi : 4*(energy x+E) ≤ b^2*(4*A+n)) :
    cross x E A a b ∨ (0 < level x E A b ∧ cross x E A b d) := by
  rcases le_or_gt (level x E A b) 0 with h|h
  · left
    refine ⟨h,round x a,?_⟩
    unfold score
    linarith only [lo,loss x a ha]
  right
  refine ⟨h,?_,round x b,h⟩
  have non : 0 ≤ energy (err x (round x d) d) := sum_nonneg fun _ _ => sq_nonneg _
  have nb : 0 ≤ (n:ℤ) := by positivity
  have budget : (n:ℤ)*b ≤ 4*A*(d-b) := by
    linarith only [mul_le_mul_of_nonneg_left (bd.le.trans step) nb,
      mul_le_mul_of_nonneg_right hr (sub_nonneg.mpr bd.le)]
  have hb := ha.trans ab
  have delta : 0 ≤ 4*A*(d-b)*d := by
    have pa : 0 ≤ A := by omega
    exact mul_nonneg (mul_nonneg (by positivity) (sub_nonneg.mpr bd.le)) (hb.trans bd).le
  unfold level score
  linarith only [non,hi,mul_le_mul_of_nonneg_right budget hb.le,delta]

/--
id: F4089
from: [I0608, F3039]
keywords: [coordinate contribution, signed rounding, radius budget]

Each coordinate contributes at least d²·|h|(|h|−1) toward the score.
This lower bound is nonnegative over the integers.
-/
theorem cell (x h d : ℤ) (hd : 0 < d) (hr : rn x d = h) :
    d^2*(h^2-|h|) ≤ x^2-(x-d*h)^2 := by
  have t := (nearest x d h hd).mp hr
  rcases le_total 0 h with a|a
  · rw [abs_of_nonneg a]
    linarith only [mul_le_mul_of_nonneg_left t.1 (mul_nonneg hd.le a)]
  · rw [abs_of_nonpos a]
    linarith only [mul_le_mul_of_nonpos_left t.2.le (mul_nonpos_of_nonneg_of_nonpos hd.le a)]

/--
id: F4090
from: [I0608, F4089]
keywords: [integer budget, short direction, radius crossing, stabilizer]

The positive stabilizer makes the integer budget strict at the
passing divisor. No lower witness or empirical norm is required.
-/
theorem budget (x h : Vec n) (E A d : ℤ) (he : 0 < E) (hd : 0 < d)
    (near : round x d = h) (ok : score x h E A d ≤ 0) :
    energy h - l1 h < A := by
  have each : d^2*(energy h-l1 h) ≤ energy x-energy (err x h d) := by
    unfold energy l1
    rw [← sum_sub_distrib,mul_sum,← sum_sub_distrib]
    exact sum_le_sum fun i _ => cell _ _ _ hd (congrFun near i)
  apply lt_of_mul_lt_mul_left _ (sq_nonneg d)
  unfold score at ok
  linarith only [he,ok,each]

/--
id: F4091
from: [I0608]
keywords: [integer tangent, absolute sum, squared norm, normalized scale]

The chord at adjacent integer magnitudes k and k+1 has no
interior integer point. This gives both a linear and a quadratic cap.
-/
theorem tangent (h : Vec n) (k : ℤ) (hk : 0 < k)
    (ok : energy h-l1 h < n*k^2) :
    2*l1 h < n*(2*k+1) ∧ 2*energy h < n*(2*k^2+2*k+1) := by
  have line (i : Fin n) : 2*k*|h i| ≤ (h i)^2 - |h i| + k*(k+1) := by
    have quad : 0 ≤ (|h i|-k)*(|h i|-k-1) := by
      by_cases a : |h i| ≤ k
      · exact mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
      · exact mul_nonneg (by omega) (by omega)
    linarith only [quad,sq_abs (h i)]
  have agg := sum_le_sum (s:=univ) fun i _ => line i
  rw [← mul_sum,sum_add_distrib,sum_sub_distrib,sum_const,card_univ,
    Fintype.card_fin,nsmul_eq_mul] at agg
  have top : 2*l1 h < n*(2*k+1) := by
    apply lt_of_mul_lt_mul_left _ hk.le
    unfold energy l1 at *
    linarith only [agg,ok]
  exact ⟨top, by linarith only [top,ok]⟩

end Akita.SquaredRadius
