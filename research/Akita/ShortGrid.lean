import Akita.GridSweep
import Akita.DeltaForgetting

/-! I0610. Stop both quantization rays early at a cutoff independent
of the signed capacity. Signed factors may have different dimensions. -/
namespace Akita.ShortGrid
open Finset ProductGrid
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

def rect (x : I → ℝ) (y : J → ℝ) (p : I × J) := x p.1 * y p.2

/--
id: F4123
from: [I0610, F2739, E04314]
keywords: [outer product, energy, flattened matrix, Frobenius norm]

The squared energy of the flattened product factors.
-/
theorem rectangle (x : I → ℝ) (y : J → ℝ) :
    DeltaEnergy.sq (rect x y) = energy x * energy y := by
  rw [DeltaEnergy.sq,Fintype.sum_prod_type]
  simp only [rect,mul_pow,energy,← mul_sum,← sum_mul]

/--
id: F4124
from: [I0610, F2694, F4123, E04314]
keywords: [rank one approximation, short factor, incumbent, sweep cutoff]

The target and residual Frobenius bounds imply a product bound
on the two squared energies, even at zero.
-/
theorem cap (x a : I → ℝ) (y b : J → ℝ) (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (size : energy x * energy y ≤ p^2)
    (good : price x y 0 0 a b ≤ q^2) :
    energy a * energy b ≤ (p+q)^2 := by
  have gap : DeltaEnergy.sq (rect x y-rect a b) ≤ q^2 := by
    rw [DeltaEnergy.sq,Fintype.sum_prod_type]
    simpa only [Pi.sub_apply,rect,price,zero_mul,add_zero] using good
  have t := DeltaForgetting.triangle (rect x y) (rect x y-rect a b) p q hp hq
    (by rwa [rectangle]) gap
  rwa [sub_sub_cancel,rectangle] at t

/--
id: F4125
from: [I0610, F2739, F2741, F2742, F4124, E04314]
keywords: [global optimum, two-sided sweep, scalar search, cutoff, constrained least squares]

For any candidate at most as expensive as the incumbent, at least
one of the two truncated rays supplies a factor whose best partner
matches or beats it. No cutoff is placed on that partner.
-/
theorem sweep (x : I → ℝ) (y : J → ℝ) (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (size : energy x * energy y ≤ p^2)
    (P : (I → ℝ) → Prop) (Q : (J → ℝ) → Prop)
    (A : ℝ → I → ℝ) (B : ℝ → J → ℝ)
    (one : ∀ t, P (A t) ∧ ∀ a, P a → fit x t (A t) ≤ fit x t a)
    (two : ∀ t, Q (B t) ∧ ∀ b, Q b → fit y t (B t) ≤ fit y t b)
    (a : I → ℝ) (b : J → ℝ) (ha : P a) (hb : Q b)
    (good : price x y 0 0 a b ≤ q^2) :
    (∃ t, energy (A t) ≤ p+q ∧ price x y 0 0 (A t) (B (ray x (A t) 0)) ≤ price x y 0 0 a b) ∨
    (∃ t, energy (B t) ≤ p+q ∧ price x y 0 0 (A (ray y (B t) 0)) (B t) ≤ price x y 0 0 a b) := by
  obtain ⟨t,u,_,l⟩ := search x y 0 0 le_rfl le_rfl P Q A B one two a b ha hb
  let r := ray x (A t) 0
  have bound := cap x (A t) y (B r) p q hp hq size (l.trans good)
  rcases le_or_gt (energy (A t)) (p+q) with h|h
  · exact Or.inl ⟨t,h,l⟩
  right
  refine ⟨r,?_,le_trans ?_ l⟩
  · by_contra! e
    have strict := mul_lt_mul_of_pos_right h (lt_of_le_of_lt (add_nonneg hp hq) e)
    linarith only [bound,strict,mul_le_mul_of_nonneg_left e.le (add_nonneg hp hq)]
  exact move x (A t) _ y (B r) 0 0 le_rfl ((one _).2 _ u)

/--
id: F4126
from: [I0610, F2739, F2747, F2748, E04314]
keywords: [angular rejection, continuous partner, rank one approximation, projection residual]

A direction must explain enough of the target regardless of which
integer partner it uses. The test has no division by the code energy.
-/
theorem angular (x a : I → ℝ) (y b : J → ℝ) (q : ℝ)
    (good : price x y 0 0 a b ≤ q) :
    (energy x*energy y-q)*energy a ≤ (inner a x)^2*energy y := by
  have pos : 0 ≤ energy a := sum_nonneg fun _ _ => sq_nonneg _
  have r : 0 ≤ energy a^2*energy b - 2*energy a*inner a x*inner b y +
      (inner a x)^2*energy y := by
    generalize energy a = z
    generalize inner a x = w
    simp only [energy,inner,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    apply sum_nonneg
    intro j _
    exact (sq_nonneg (z*b j-w*y j)).trans (le_of_eq (by ring))
  rw [expand] at good
  linarith only [r,mul_le_mul_of_nonneg_right good pos]

/--
id: F4127
from: [I0610, F2745, E04314]
keywords: [marginal cost, sorted breakpoints, integer energy, ties, ray complexity]

At most sqrt(width times cutoff) unit increments per short ray.
The estimate counts simultaneous coordinates with multiplicity.
-/
theorem events (a : I → ℕ) (c : ℕ) (low : ∑ i, (a i)^2 ≤ c) :
    (∑ i, a i)^2 ≤ Fintype.card I * c := by
  have s := sum_mul_sq_le_sq_mul_sq univ (fun _ : I => (1:ℕ)) a
  simp only [one_mul,one_pow,sum_const,card_univ,smul_eq_mul,mul_one] at s
  exact s.trans (Nat.mul_le_mul_left _ low)

end
end Akita.ShortGrid
