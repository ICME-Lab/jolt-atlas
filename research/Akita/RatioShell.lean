import Akita.RatioPrecision

/-! I0687. The two triangular sums have different tie conventions. -/
namespace Akita.RatioShell
open Finset RatioDirection RatioGrid
variable {I : Type} [Fintype I]

def S (m h : I → ℤ) := RatioDirection.norm (out m h)
def L (m h : I → ℤ) := ∑ i, (m i)^2 * |h i|
def lower (m h : I → ℤ) := S m h-L m h
def upper (m h : I → ℤ) := S m h+L m h
def shell (m h : I → ℤ) (P Q : ℤ) :=
  Q*lower m h ≤ P ∧ P ≤ Q*upper m h ∧
  (∀ i, h i < 0 → Q*lower m h < P) ∧ (∀ i, 0 < h i → P < Q*upper m h)
def attainable (m h : I → ℤ) (P Q : ℤ) :=
  ∃ x p q, admissible m x h P Q p q

def localTerm (m x h p q : ℤ) := 2*(q*x-p*m*h)*(m*h)

/--
id: F4793
from: [I0608, I0687, F3039, F4089, F4768, E04856]
keywords: [signed local cost, strict endpoint, half tie, rounded cell]

The sign of a nonzero code decides which side of its mixed
moment interval is strict.
-/
theorem localBounds (m x h p q : ℤ) (hm : 0 < m) (hp : 0 < p)
    (c : RadiusCrossing.rn (q*x) (p*m)=h) :
    -p*(m^2* |h|) ≤ localTerm m x h p q ∧ localTerm m x h p q ≤ p*(m^2* |h|) ∧
    (h < 0 → -p*(m^2* |h|) < localTerm m x h p q) ∧
    (0 < h → localTerm m x h p q < p*(m^2* |h|)) := by
  obtain ⟨lo,hi⟩ := (RadiusCrossing.nearest _ _ _ (mul_pos hp hm)).mp c
  unfold localTerm
  rcases lt_trichotomy h 0 with a|rfl|a
  · rw [abs_of_neg a]
    have neg := mul_neg_of_pos_of_neg hm a
    have l := mul_lt_mul_of_neg_right hi neg
    have u := mul_le_mul_of_nonpos_right lo neg.le
    exact ⟨by linarith only [l],by linarith only [u],fun _ => by linarith only [l],
      fun k => absurd k (not_lt_of_ge a.le)⟩
  · simp
  · rw [abs_of_pos a]
    have pos := mul_pos hm a
    have l := mul_le_mul_of_nonneg_right lo pos.le
    have u := mul_lt_mul_of_pos_right hi pos
    exact ⟨by linarith only [l],by linarith only [u],fun k => absurd k (not_lt_of_ge a.le),
      fun _ => by linarith only [u]⟩

/--
id: F4794
from: [I0684, I0687, F4765, F4768, E04856]
keywords: [mixed moment, rational target, centered sum, channel grid]

The scalar equation is precisely a signed sum of these local terms.
-/
theorem identity (m x h : I → ℤ) (P Q p q : ℤ) (c : admissible m x h P Q p q) :
    Q*(∑ i, localTerm (m i) (x i) (h i) p q) = p*(P-Q*S m h) := by
  have agg : ∑ i, localTerm (m i) (x i) (h i) p q =
      q*num x (out m h)-2*p*S m h := by
    simp only [localTerm,num,S,RatioDirection.norm,out,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [agg]
  unfold S
  linarith only [c.2.2.1]

/--
id: F4795
from: [I0684, I0687, F4768, F4793, F4794, E04856]
keywords: [necessary conditions, signed endpoints, energy shell, product steps]

Every admitted direction is in the closed shell. A single negative
word opens the lower face and a single positive word opens the upper.
-/
theorem necessary (m x h : I → ℤ) (P Q p q : ℤ)
    (hm : ∀ i, 0 < m i) (hq : 0 < Q) (c : admissible m x h P Q p q) :
    shell m h P Q := by
  have b (i : I) := localBounds (m i) (x i) (h i) p q (hm i) c.1
    (congrFun c.2.2.2 i)
  have low := sum_le_sum (s:=univ) fun i _ => (b i).1
  have high := sum_le_sum (s:=univ) fun i _ => (b i).2.1
  have id := identity _ _ _ _ _ _ _ c
  unfold shell lower upper L
  rw [← mul_sum] at low high
  refine ⟨?_,?_,?_,?_⟩
  · apply le_of_mul_le_mul_left _ c.1
    linarith only [id,mul_le_mul_of_nonneg_left low hq.le]
  · apply le_of_mul_le_mul_left _ c.1
    linarith only [id,mul_le_mul_of_nonneg_left high hq.le]
  · intro i hi
    have lt := sum_lt_sum (s:=univ) (fun j _ => (b j).1) ⟨i,mem_univ i,(b i).2.2.1 hi⟩
    rw [← mul_sum] at lt
    apply lt_of_mul_lt_mul_left _ c.1.le
    linarith only [id,mul_lt_mul_of_pos_left lt hq]
  · intro i hi
    have lt := sum_lt_sum (s:=univ) (fun j _ => (b j).2.1) ⟨i,mem_univ i,(b i).2.2.2 hi⟩
    rw [← mul_sum] at lt
    apply lt_of_mul_lt_mul_left _ c.1.le
    linarith only [id,mul_lt_mul_of_pos_left lt hq]

end Akita.RatioShell
