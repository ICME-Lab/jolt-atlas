import Akita.CoordinateRadius
import Akita.DirectionGrid

/-! I0558. Transfer the norm to the next exact residual and connect
the computed FFN correction to its projected coefficient. -/
namespace Akita.GridPrefix
open Polynomial Finset LowEnergy Residue DiscreteRadius WeakCheckpoint
noncomputable section

/--
id: F3764
from: [I0558, F3679, E03926]
keywords: [odd radix, nested rounding, signed labels, SiLU]

Successive independently rounded levels at an odd ratio agree with
rounding the higher integer itself. All half ties go upward.
-/
theorem nested (x : ℝ) (a b s : ℤ) (hs : 0 ≤ s)
    (ha : -1 ≤ 2*(x-a) ∧ 2*(x-a)<1)
    (hb : -1 ≤ 2*((2*(s:ℝ)+1)*x-b) ∧ 2*((2*(s:ℝ)+1)*x-b)<1) :
    |b-(2*s+1)*a| ≤ s ∧ (b+s)/(2*s+1) = a := by
  have u : 0 < 2*(s:ℝ)+1 := by exact_mod_cast (show 0<2*s+1 by omega)
  have e : -(2*(s:ℝ)+2) < 2*((b:ℝ)-(2*s+1)*a) ∧
      2*((b:ℝ)-(2*s+1)*a)<2*s+2 := by
    constructor <;> linarith only [hb.1,hb.2,mul_le_mul_of_nonneg_left ha.1 u.le,
      mul_lt_mul_of_pos_left ha.2 u]
  have z : -(2*s+2)<2*(b-(2*s+1)*a) ∧ 2*(b-(2*s+1)*a)<2*s+2 := by exact_mod_cast e
  have p : 0<2*s+1 := by omega
  refine ⟨by rw [abs_le]; omega,le_antisymm ?_ ?_⟩
  · apply Int.lt_add_one_iff.mp
    rw [Int.ediv_lt_iff_lt_mul p]
    nlinarith only [z.2, show b-(2*s+1)*a≤s by omega]
  · rw [Int.le_ediv_iff_mul_le p,mul_comm]
    omega

/--
id: F3765
from: [I0558, F3675, F3676, E03922]
keywords: [virtual SwiGLU, Down inputs, coefficient product, activation levels]

At one scalar product term, the two collected inputs to Down give
the full level-two coefficient, including the mixed refinement.
-/
theorem collected {K : Type*} [CommRing K] (a j r u v d b e f g : K) :
    let h := r*a+j
    d*(h*u*f+h*v*e+a*u*(g-r*f)+a*v*(f-r*e)) + b*(h*u*e+a*u*(f-r*e)+a*v*e) =
    (DirectionGrid.line a j * DirectionGrid.line u v * DirectionGrid.line d b *
      DirectionGrid.quad e f g).coeff 2 := by
  dsimp only
  rw [DirectionGrid.four]
  norm_num [DirectionGrid.line,DirectionGrid.quad,sum_range_succ,coeff_add,coeff_X_mul,coeff_C,coeff_X]
  ring

/--
id: F3766
from: [I0558, F1114, F3678, E03926]
keywords: [integer radius, Euclidean norm, triangle inequality, residual]

Do not replicate a single row radius 1024 times.
-/
theorem combine (x y : Row) (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : energy x ≤ a^2) (hy : energy y ≤ b^2) :
    energy (fun i => x i + y i) ≤ (a+b)^2 := by
  have h : (∑ i, x i*y i)^2 ≤ energy x * energy y :=
    sum_mul_sq_le_sq_mul_sq univ x y
  have p : 0 ≤ energy y := sum_nonneg fun _ _ => sq_nonneg _
  have c : ∑ i, x i*y i ≤ a*b := by
    nlinarith only [h.trans (mul_le_mul hx hy p (sq_nonneg _)),mul_nonneg ha hb]
  have e : energy (fun i => x i + y i) = energy x + energy y + 2*∑ i, x i*y i := by
    unfold energy
    rw [mul_sum,←sum_add_distrib,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith only [e,c,hx,hy]

/--
id: F3767
from: [I0558, F3504, F3766, E03926]
keywords: [nearest integer, normalization, radius, signed code]

Before using the score, pay only 16 for the norm of all 1024 rounding errors.
-/
theorem nearestBound (x : Row) (d L : ℤ) (hd : 0<d) (hl : 0≤L)
    (hx : energy x ≤ (d*L)^2) : energy (code x d) ≤ (L+16)^2 := by
  let neg := fun i => -error x (code x d) d i
  have e : energy neg ≤ (16*d)^2 := by
    have t := loss x d hd
    simp only [neg,energy,neg_sq] at t ⊢
    linarith only [t]
  have q := combine _ _ _ _ (mul_nonneg hd.le hl) (show 0≤16*d by omega) hx e
  have idn : energy (fun i => x i+neg i) = d^2*energy (code x d) := by
    unfold energy
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by dsimp [neg,error]; ring
  apply le_of_mul_le_mul_left _ (show 0<d^2 by positivity)
  linarith only [idn,q]

/--
id: F3768
from: [I0558, F3323, F3725, F3766, F3767, E03926]
keywords: [energy lift, field, prefix input, update envelope, RMSNorm]

Apply after the genuine nearest codes are identified. The premises
involve a previous prefix bound and a new update bound only.
-/
theorem recover (x y : Row) (a b d : ℤ) (s : F) (hd : 0<d)
    (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : energy x ≤ a^2) (hy : energy y ≤ b^2)
    (room : a+b ≤ (2^32-17)*d)
    (test' : s = ((energy (code (fun i => x i+y i) d):ℤ):F)) :
    (s.val:ℤ) = energy (code (fun i => x i+y i) d) := by
  let h := code (fun i => x i+y i) d
  have e : energy h ≤ (2^32-17+16)^2 := by
    apply nearestBound _ _ _ hd (by decide)
    exact (combine _ _ _ _ ha hb hx hy).trans
      (pow_le_pow_left₀ (by omega) (by rw [mul_comm]; exact room) _)
  exact CubicRead.energy h (fun i => |h i|) s (fun _ => le_rfl)
    (by simp only [sq_abs]; exact e.trans_lt (by decide)) test'

/--
id: F3769
from: [I0558, F3505, F3728, F3767, E03926]
keywords: [upper score, certified radius, next projection, exact skip]

The passing score shrinks both the norm of the input for the next
prefix and the norm of the authenticated direction.
-/
theorem again (x : Row) (E R a d : ℤ) (hd : 0<d) (hr : 128≤R)
    (he : 0≤E) (h : test x E R a d) :
    energy x ≤ (d*(R+1))^2 ∧ energy (code x d) ≤ (R+17)^2 := by
  have p := CoordinateRadius.prior x E R a d hd hr he h
  exact ⟨p,by simpa only [show R+1+16=R+17 by omega] using
    nearestBound _ _ _ hd (show 0≤R+1 by omega) p⟩

end
end Akita.GridPrefix
