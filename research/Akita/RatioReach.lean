import Akita.RatioShell

/-! I0687. A single common residual magnitude realizes any allowed
point of the shell, including either of its signed faces. -/
namespace Akita.RatioReach
open Finset RatioGrid RatioDirection RatioShell
variable {I : Type} [Fintype I]

def side (v : ℤ) := if v < 0 then -1 else if 0 < v then 1 else 0
def source (m h : I → ℤ) (p e : ℤ) (i : I) := m i*(p*h i+e*side (h i))

/--
id: F4796
from: [I0687, F4793, F4795, E04856]
keywords: [nonzero vector, weighted mass, reachable direction]

A positive target rules out the zero vector even before constructing
the scale and the input.
-/
theorem live (m h : I → ℤ) (P Q : ℤ) (hm : ∀ i, 0 < m i) (hp : 0 < P)
    (ok : shell m h P Q) : 0 < L m h := by
  have some : ∃ i, h i ≠ 0 := by
    by_contra! all
    have bad := ok.2.1
    simp [RatioShell.upper,S,L,RatioDirection.norm,out,all] at bad
    omega
  obtain ⟨i,z⟩ := some
  apply sum_pos'
  · exact fun _ _ => by positivity
  · exact ⟨i,mem_univ i,mul_pos (by have := hm i; positivity) (abs_pos.mpr z)⟩

omit [Fintype I] in
/--
id: F4797
from: [I0687, F3039, F4793, E04856]
keywords: [signed residual, inverse rounding, simultaneous cell, half-open boundary]

With common magnitude e, the two global bounds and the sign
conditions put every coordinate inside its required rounding cell.
-/
theorem round (m h : I → ℤ) (p e : ℤ) (hm : ∀ i, 0 < m i) (hp : 0 < p)
    (lo : -p ≤ 2*e) (hi : 2*e ≤ p)
    (neg : ∀ i, h i < 0 → -p < 2*e) (pos : ∀ i, 0 < h i → 2*e < p) :
    gridCode m (source m h p e) p 1=h := by
  funext i
  have pm := mul_pos hp (hm i)
  rw [gridCode,RadiusCrossing.nearest _ _ _ pm,source]
  rcases lt_trichotomy (h i) 0 with a|a|a
  · rw [side,if_pos a]
    constructor
    · linarith only [mul_le_mul_of_nonneg_right hi (hm i).le]
    · linarith only [mul_lt_mul_of_pos_right (neg i a) (hm i)]
  · simp only [a,side,lt_self_iff_false,ite_false,mul_zero,add_zero,sub_zero]
    omega
  · rw [side,if_neg (not_lt.mpr a.le),if_pos a]
    constructor
    · linarith only [mul_le_mul_of_nonneg_right lo (hm i).le]
    · linarith only [mul_lt_mul_of_pos_right (pos i a) (hm i)]

/--
id: F4798
from: [I0687, F4794, E04856]
keywords: [proportional residual, integer realization, score identity]

The signed perturbation contributes exactly e times the total
weighted magnitude to the inner product.
-/
theorem exactNum (m h : I → ℤ) (p e : ℤ) :
    num (source m h p e) (out m h) = 2*(p*S m h+e*L m h) := by
  unfold num S RatioDirection.norm L
  simp only [mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold source out side
  rcases lt_trichotomy (h i) 0 with a|a|a
  · rw [if_pos a,abs_of_neg a]
    ring
  · simp [a]
  · rw [if_neg (not_lt.mpr a.le),if_pos a,abs_of_pos a]
    ring

/--
id: F4799
from: [I0687, F4796, F4797, F4798, E04856]
keywords: [sufficient condition, exact inverse, integer input, rational energy]

Every point in the signed shell has an explicit integer input and
an integer scale, with no denominator needed for this realization.
-/
theorem realize (m h : I → ℤ) (P Q : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (ok : shell m h P Q) :
    let p := 2*Q*L m h
    let e := P-Q*S m h
    admissible m (source m h p e) h P Q p 1 := by
  have l := live _ _ _ _ hm hp ok
  have pp : 0 < 2*Q*L m h := by positivity
  refine ⟨pp,by decide,?_,?_⟩
  · rw [exactNum]
    unfold S
    ring
  · unfold shell lower RatioShell.upper at ok
    apply round _ _ _ _ hm pp
    · linarith only [ok.1]
    · linarith only [ok.2.1]
    · intro i a
      linarith only [ok.2.2.1 i a]
    · intro i a
      linarith only [ok.2.2.2 i a]

/--
id: F4800
from: [I0686, I0687, F4791, F4795, F4799, E04853, E04856]
keywords: [exact image, weighted shell, necessary and sufficient, signed half ties]

The signed triangular shell characterizes the complete image
over unrestricted integer inputs at the chosen steps and energy.
-/
theorem image (m h : I → ℤ) (P Q : ℤ) (hm : ∀ i, 0 < m i) (hp : 0 < P) (hq : 0 < Q) :
    attainable m h P Q ↔ shell m h P Q := by
  constructor
  · rintro ⟨x,p,q,c⟩
    exact necessary m x h P Q p q hm hq c
  · intro ok
    exact ⟨_,_,_,realize _ _ _ _ hm hp hq ok⟩

end Akita.RatioReach
