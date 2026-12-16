import Akita.GramCap
import Akita.CommonMass

/-! I0479. Register the value projection in the actual output direction. -/
namespace Akita.ValueDirection
open Finset Readback RawHead
noncomputable section
variable {I C H J : Type*} [Fintype I] [Fintype C] [Fintype H] [Fintype J]

/--
id: F3273
from: [I0479, F3250, F3272, E03401]
keywords: [output direction, signed cancellation, RMSNorm, projection, Cauchy inequality]

Only the length of the contracted row, with and without gains, matters.
-/
theorem direction (w : C → I → ℝ) (o : C → ℝ) (t g e : I → ℝ) (u v r s : ℝ)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (ht : DeltaEnergy.sq t ≤ u^2) (he : DeltaEnergy.sq e ≤ v^2)
    (ha : DeltaEnergy.sq (fun i => g i * back w o i) ≤ r^2)
    (hb : DeltaEnergy.sq (back w o) ≤ s^2) :
    |dot o (proj w (fun i => g i*t i-e i))| ≤ u*r+v*s := by
  have cs (a b : I → ℝ) (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y)
      (asq : DeltaEnergy.sq a ≤ x^2) (bsq : DeltaEnergy.sq b ≤ y^2) :
      |dot a b| ≤ x*y := by
    have h : (dot a b)^2 ≤ DeltaEnergy.sq a * DeltaEnergy.sq b :=
      sum_mul_sq_le_sq_mul_sq univ a b
    apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hx hy)).mp
    rw [sq_abs,mul_pow]
    exact h.trans (mul_le_mul asq bsq (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))
  have idn : dot o (proj w (fun i => g i*t i-e i)) =
      dot t (fun i => g i * back w o i) - dot e (back w o) := by
    simp only [proj,dot,back,mul_sum,← sum_sub_distrib]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [idn]
  exact (abs_sub ..).trans (add_le_add (cs _ _ _ _ hu hr ht ha) (cs _ _ _ _ hv hs he hb))

/--
id: F3274
from: [I0479, F3273, E03401]
keywords: [value rounding, output row, projected error, fixed point]

A single rounding error vector is charged by the absolute row sum.
-/
theorem rounded (o x y : C → ℝ) (a b d : ℝ) (ha : 0 ≤ a)
    (hx : |dot o x| ≤ b) (hy : ∀ i, |y i-a*x i| ≤ d) :
    |dot o y| ≤ a*b + (∑ i, |o i|)*d := by
  have idn : dot o y = a*dot o x + ∑ i, o i*(y i-a*x i) := by
    simp only [dot,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [idn]
  apply (abs_add_le ..).trans
  rw [abs_mul,abs_of_nonneg ha,sum_mul]
  refine add_le_add (mul_le_mul_of_nonneg_left hx ha) ((abs_sum_le_sum_abs _ _).trans ?_)
  exact sum_le_sum fun i _ => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hy i) (abs_nonneg _)

/--
id: F3275
from: [I0479, F2963, F3273, F3274, E03401]
keywords: [common mass, grouped query attention, output projection, accumulator]

Weights are shared inside each head. Contract all channels before
taking absolute values, even with arbitrary sharing between heads.
-/
theorem envelope (o : H → C → ℝ) (v : H → J → C → ℝ) (p : H → J → ℝ)
    (b : H → ℝ) (R : ℝ) (hp : ∀ h j, 0 ≤ p h j) (ht : ∀ h, ∑ j, p h j = R)
    (hv : ∀ h j, |dot (o h) (v h j)| ≤ b h) :
    |∑ h, ∑ i, o h i * ∑ j, p h j * v h j i| ≤ R * ∑ h, b h := by
  apply (abs_sum_le_sum_abs _ _).trans
  rw [mul_sum]
  apply sum_le_sum
  intro h _
  have idn : (∑ i, o h i * ∑ j, p h j * v h j i) = ∑ j, p h j * dot (o h) (v h j) := by
    simp only [dot,mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [idn,← ht h,sum_mul]
  apply (abs_sum_le_sum_abs _ _).trans
  exact sum_le_sum fun j _ => by
    rw [abs_mul,abs_of_nonneg (hp h j)]
    exact mul_le_mul_of_nonneg_left (hv h j) (hp h j)

/--
id: F3276
from: [I0479, F0768, E03404]
keywords: [canonical residual, high word, signed difference, sparse correction]

Both directions of the high-word test, at a variable cap.
-/
theorem high (x y a b k : ℤ) (hx : -32768 ≤ x ∧ x < 32768)
    (hy : -32768 ≤ y ∧ y < 32768) :
    let z := y + 65536*b - (x + 65536*a)
    (|z| ≤ 65536*k → |b-a| ≤ k) ∧ (|b-a| ≤ k → |z| ≤ 65536*k+65535) := by
  dsimp
  simp only [abs_le]
  omega

/--
id: F3277
from: [I0479, F2964, F2965, F3197, F3276, E03404]
keywords: [modular lift, output quotient, residual difference, asymmetric bounds]

Known low words and a bounded change in high word suffice for
the final rounded quotient at any positive denominator with room.
-/
theorem update {P : ℕ} (q : ℕ) (n r x y a b k B : ℤ) (hq : 0 < q)
    (hx : -32768 ≤ x ∧ x < 32768) (hy : -32768 ≤ y ∧ y < 32768)
    (hd : |b-a| ≤ k) (hr : 0 ≤ r ∧ r < q) (hn : |n| ≤ B)
    (room : B+(q:ℤ)/2+(q:ℤ)*(65536*k+65535) < P)
    (eqn : ((n+(q:ℤ)/2-r : ℤ):ZMod P) =
        (q:ZMod P) * ((y+65536*b-(x+65536*a) : ℤ):ZMod P)) :
    y+65536*b-(x+65536*a) = (n+(q:ℤ)/2)/(q:ℤ) := by
  have h := WeakDivision.integer q _ _ _ _ ((high x y a b k hx hy).2 hd)
    (by rw [abs_le] at hn ⊢; omega) room eqn
  have t : n+(q:ℤ)/2 = r + (q:ℤ)*(y+65536*b-(x+65536*a)) := by omega
  rw [t,Int.add_mul_ediv_left _ _ (by omega),Int.ediv_eq_zero_of_lt hr.1 hr.2,zero_add]

end
end Akita.ValueDirection
