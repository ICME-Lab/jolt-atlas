import Akita.FFNGram
import Akita.FoldedCover

/-! I0488. A cubic time reduction and integer headroom from group energies. -/
namespace Akita.CubicRead
open Finset AffineChannels

variable {I J L : Type*} [Fintype I] [Fintype J] [Fintype L]
variable {F : Type*} [CommRing F]

def evaluate (a b c s t u g : F) :=
  u*(a + g*(b+c*g)) + s*u^2 + t*g^2

/--
id: F3321
from: [I0488, F0734, F3095, E03463, E03474]
keywords: [cubic time fold, square energy, weighted round, gate predictor]

A square Gate label and two separate energy checks can share a cubic
round. The last coefficient is independent of the two energy checks.
-/
theorem line (a b c s t u g d e w r : F) :
    evaluate a b c s t (u+r*d) (g+r*e) =
      (1-w)*evaluate a b c s t u g + w*evaluate a b c s t (u+d) (g+e) +
      (r-w)*(evaluate a b c s t (u+d) (g+e)-evaluate a b c s t u g) +
      r*(r-1)*((u*c+t)*e^2+d*e*(b+2*c*g)+s*d^2+(1+r)*c*d*e^2) := by
  unfold evaluate
  ring

/--
id: F3322
from: [I0488, F3088, F3097, F3321, E03474]
keywords: [cubic terminal, time projection, energy aggregation, shared row]

The two terminal factors both see a single projected input, including
the biased Gate terms and the squared-energy terms.
-/
theorem terminal (x : I → L → F) (u g : J → L → F) (p : I → F)
    (a b c s t : J → F) :
    (∑ j, evaluate (a j) (b j) (c j) (s j) (t j)
      (∑ i, p i * dot (x i) (u j)) (∑ i, p i * dot (x i) (g j))) =
    ∑ j, evaluate (a j) (b j) (c j) (s j) (t j)
      (dot (tap p x) (u j)) (dot (tap p x) (g j)) := by
  have h (v : L → F) : (∑ i, p i * dot (x i) v) = dot (tap p x) v := by
    simpa [affine] using AffineChannels.linear p x v v 1 0 0
  simp_rw [h]

/--
id: F3323
from: [I0488, F0058, F1354, E03464, E03474]
keywords: [row energy, canonical lift, column envelope, Gate projection]

Nonnegative sums of squares can use the entire field interval.
Their inputs must already be the integer projections of the genuine row.
-/
theorem energy {P : ℕ} [NeZero P] (x m : J → ℤ) (c : ZMod P)
    (hx : ∀ j, |x j| ≤ m j) (room : (∑ j, m j^2) < (P:ℤ))
    (eqn : c = ((∑ j, x j^2 : ℤ) : ZMod P)) :
    (c.val : ℤ) = ∑ j, x j^2 := by
  let e := ∑ j, x j^2
  have h : 0 ≤ e := sum_nonneg fun j _ => sq_nonneg _
  have b : e < (P:ℤ) := lt_of_le_of_lt (sum_le_sum fun j _ => by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg (x j)) (hx j) 2) room
  have d : e.toNat < P := by omega
  have v : c = (e.toNat : ZMod P) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg h]
    exact eqn
  rw [v,ZMod.val_natCast_of_lt d,Int.toNat_of_nonneg h]

/--
id: F3324
from: [I0488, F3323, E03474]
keywords: [fourth moment, block energy, integer headroom, hidden group]

Only the inner second moments need field lifting. Squaring each of
them as an integer gives an upper bound on the full fourth moment.
-/
theorem fourth (g : I × J → ℤ) :
    (∑ z, (g z^2)^2) ≤ ∑ i, (∑ j, g (i,j)^2)^2 := by
  rw [Fintype.sum_prod_type]
  apply sum_le_sum
  intro i _
  rw [pow_two, sum_mul]
  apply sum_le_sum
  intro j _
  rw [pow_two]
  exact mul_le_mul_of_nonneg_left
    (single_le_sum (f := fun k => g (i,k)^2) (fun _ _ => sq_nonneg _) (mem_univ j)) (sq_nonneg _)

/--
id: F3325
from: [I0488, F3120, F3323, F3324, E03474]
keywords: [Down projection, registered coefficient, integer Cauchy, energy lift]

Bound one output term after absorbing a different coefficient into
each Down weight. The square budget may come from several blocks.
-/
theorem component (d u x : I → ℤ) (M V : ℤ)
    (hd : ∀ i, |d i| ≤ M) (hv : (∑ i, x i^2) ≤ V) :
    (∑ i, d i*u i*x i)^2 ≤ M^2*(∑ i, u i^2)*V := by
  have w : (∑ i, (d i*u i)^2) ≤ M^2*(∑ i, u i^2) := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right
      (by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg (d i)) (hd i) 2) (sq_nonneg _)
  exact (sum_mul_sq_le_sq_mul_sq univ (fun i => d i*u i) x).trans
    (mul_le_mul w hv (sum_nonneg fun i _ => sq_nonneg _)
      (mul_nonneg (sq_nonneg _) (sum_nonneg fun i _ => sq_nonneg _)))

/--
id: F3326
from: [I0488, F3321, F3324, F3325, E03474]
keywords: [square Gate, weak integer budget, output rounding, integer envelope]

Use independent component budgets before taking the sum. This also
bounds any partial sum for which the same component caps hold.
-/
theorem certify (d a b c u g : I × J → ℤ) (A B C X Y Z : ℤ)
    (ha : ∀ i, |d i*a i| ≤ A) (hb : ∀ i, |d i*b i| ≤ B) (hc : ∀ i, |d i*c i| ≤ C)
    (hx : 0 ≤ X) (hy : 0 ≤ Y) (hz : 0 ≤ Z)
    (w : A^2*(∑ i, u i^2)*(∑ _ : I × J, (1:ℤ)^2) ≤ X^2)
    (v : B^2*(∑ i, u i^2)*(∑ i, g i^2) ≤ Y^2)
    (r : C^2*(∑ i, u i^2)*(∑ i, (∑ j, g (i,j)^2)^2) ≤ Z^2) :
    |∑ i, d i*u i*(a i+g i*(b i+c i*g i))| ≤ X+Y+Z := by
  have t1 := (component (fun i => d i*a i) u (fun _ => 1) A _ ha le_rfl).trans w
  have t2 := (component (fun i => d i*b i) u g B _ hb le_rfl).trans v
  have t3 := (component (fun i => d i*c i) u (fun i => g i^2) C _ hc (fourth g)).trans r
  have aux (a b : ℤ) (p : 0 ≤ b) (q : a^2 ≤ b^2) : |a| ≤ b := by
    rw [abs_le]
    constructor <;> nlinarith
  have e := add_le_add (add_le_add (aux _ _ hx t1) (aux _ _ hy t2)) (aux _ _ hz t3)
  refine le_trans ?_ e
  refine le_trans ?_ (le_trans (abs_add_le _ _) (add_le_add (abs_add_le _ _) le_rfl))
  apply le_of_eq
  congr 1
  rw [← sum_add_distrib,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

end Akita.CubicRead
