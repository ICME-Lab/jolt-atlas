import Akita.RadiusLadder
import Akita.FFNGram
import Akita.VirtualSwiGLU

/-! I0523. Use the common-input product bound before either input
rounding. The fine prefix changes the sufficient lifting interval. -/
namespace Akita.FoldedPrefix
open Finset RadiusCrossing
variable {I J : Type*} [Fintype I] [Fintype J]

/--
id: F3517
from: [I0523, F3039, F3124, E03684]
keywords: [signed nearest, magnitude, activation, dyadic lift]

An activation with magnitude below the rounded input inherits the
half-unit allowance. This is also valid at negative ties.
-/
theorem rounded (x d y : ℤ) (hd : 0 < d) (hy : |y| ≤ |rn x d|) :
    d* |y| ≤ |x| + d/2 := by
  have e := (nearest x d _ hd).mp rfl
  apply (mul_le_mul_of_nonneg_left hy hd.le).trans
  rw [← abs_of_pos hd,← abs_mul,abs_le,abs_of_pos hd]
  have := le_abs_self x
  have := neg_le_abs x
  omega

/--
id: F3518
from: [I0523, F3126, F3517, E03684]
keywords: [direct MLP, Gate rounding, Up rounding, product rounding, absolute error]

The total charge besides the unrounded product is linear in both
raw magnitudes. Include the final Q8 product rounding as well.
-/
theorem directTerm (u g f : ℤ) (hf : |f| ≤ |rn g 65536|) :
    2^40 * |rn (rn u 65536 * f) 256| ≤
      |u*g|+32768*(|u|+|g|)+(2^30+2^39) := by
  have a := rounded u 65536 _ (by decide) (le_refl |rn u 65536|)
  have b := rounded g 65536 _ (by decide) hf
  have c := rounded (rn u 65536*f) 256 _ (by decide) (le_refl |rn (rn u 65536*f) 256|)
  norm_num at a b c
  have p := mul_le_mul a b (mul_nonneg (by decide) (abs_nonneg _))
    (add_nonneg (abs_nonneg _) (by decide))
  rw [abs_mul]
  linarith only [p,c]

/--
id: F3519
from: [I0523, F3126, F3517, E03684]
keywords: [uncapped SiLU, virtual FFN, identity tail, arbitrary label precision]

For a virtual Up projection the only charge is the Gate conversion
to the activation grid. The scale can vary between configurations.
-/
theorem virtual (d u g f : J → ℤ) (q P U : ℤ) (hq : 0 < q)
    (hf : ∀ j, |f j| ≤ |rn (g j) q|)
    (hp : (∑ j, |d j| * |u j*g j|) ≤ P)
    (hu : (∑ j, |d j| * |u j|) ≤ U) :
    q* |∑ j, d j*(u j*f j)| ≤ P+q/2*U := by
  apply (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) hq.le).trans
  apply le_trans _ (add_le_add hp (mul_le_mul_of_nonneg_left hu (by omega : 0 ≤ q/2)))
  rw [mul_sum,mul_sum,← sum_add_distrib]
  apply sum_le_sum
  intro j _
  simp only [abs_mul]
  have e := mul_le_mul_of_nonneg_left (rounded _ _ _ hq (hf j))
    (mul_nonneg (abs_nonneg (d j)) (abs_nonneg (u j)))
  linarith only [e]

/--
id: F3520
from: [I0523, F3518, E03684]
keywords: [ordinary FFN, product Gram, direct Down, scaled prefix, weighted errors]

The product Gram can also control the direct path with three rounds.
-/
theorem direct (d u g f : J → ℤ) (P U G : ℤ)
    (hf : ∀ j, |f j| ≤ |rn (g j) 65536|)
    (hp : (∑ j, |d j| * |u j*g j|) ≤ P)
    (hu : (∑ j, |d j| * |u j|) ≤ U) (hg : (∑ j, |d j| * |g j|) ≤ G) :
    2^40* |∑ j, d j*rn (rn (u j) 65536*f j) 256| ≤
      P+32768*(U+G)+(2^30+2^39)*∑ j, |d j| := by
  apply (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by decide : (0:ℤ) ≤ 2^40)).trans
  apply le_trans _ (add_le_add_left (add_le_add hp
    (mul_le_mul_of_nonneg_left (add_le_add hu hg) (by decide : (0:ℤ) ≤ 32768))) _)
  rw [mul_sum,← sum_add_distrib,mul_sum,← sum_add_distrib,mul_sum,← sum_add_distrib]
  apply sum_le_sum
  intro j _
  rw [abs_mul]
  have e := mul_le_mul_of_nonneg_left (directTerm (u j) _ _ (hf j)) (abs_nonneg (d j))
  linarith only [e]

/--
id: F3521
from: [I0523, F3128, F3519, F3520, E03684, E03685]
keywords: [absolute Gram, upward rounding, integer bound, short response]

An entrywise overestimate of the absolute product kernel suffices.
The final floor uses exact integer comparisons.
-/
theorem price (x : I → ℤ) (u g : J → I → ℤ) (d : J → ℤ) (W : J → J → ℤ)
    (L P : ℤ) (hp : 0 ≤ P) (row : AffineChannels.dot x x ≤ L^2)
    (entry : ∀ j k, |AffineChannels.dot (u j) (u k)*AffineChannels.dot (g j) (g k)| ≤ W j k)
    (cap : (L^2)^2 * (∑ j, ∑ k, |d j| * |d k| *W j k) < (P+1)^2) :
    (∑ j, |d j| * |AffineChannels.dot x (u j)*AffineChannels.dot x (g j)|) ≤ P := by
  have step := FFNGram.mixed x u g (fun j => |d j|) (fun _ => abs_nonneg _) L row
  have e := step.trans_lt (lt_of_le_of_lt
    (mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => sum_le_sum fun k _ =>
      mul_le_mul_of_nonneg_left (entry j k) (mul_nonneg (abs_nonneg _) (abs_nonneg _)))
      (sq_nonneg (L^2))) cap)
  by_contra! h
  exact e.not_ge (pow_le_pow_left₀ (by omega) (Int.add_one_le_of_lt h) 2)

/--
id: F3522
from: [I0523, F3197, F3507, E03684, E03685]
keywords: [wide numerator, exact prefix, full prime, signed carry, modular equality]

Two bounded endpoints leave more than a signed machine word for the
true update. It can be accumulated before the final change of unit.
-/
theorem update (x y n : ℤ) (hx : |x| ≤ 2^59) (hy : |y| ≤ 2^59)
    (hn : |n| ≤ 17293822569102704580)
    (eq : (n : ZMod RoundTie.P) = ((x-y : ℤ) : ZMod RoundTie.P)) :
    x = y+n := by
  have b : |x-y| ≤ 2^60 := (abs_sub x y).trans (by omega)
  have e := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ b hn
    (by norm_num [RoundTie.P]) (by simpa using eq)
  simp only [Nat.cast_one,one_mul] at e
  omega

/--
id: F3523
from: [I0523, F3039, F3507, F3522, E03672, E03685]
keywords: [prefix induction, signed update, raw numerator, discrete radius]

Use only the interval and current energy for the next state bound,
then lift the larger update. There is no rounding of the carried state.
-/
theorem carry (x h y n : LowEnergy.Row) (d : ℤ) (hd : 0 < d) (top : d ≤ 2^48)
    (budget : d^2*Residue.energy h ≤ 2^116)
    (rounded' : ∀ j, -d ≤ 2*DiscreteRadius.error x h d j ∧ 2*DiscreteRadius.error x h d j < d)
    (hy : ∀ j, |y j| ≤ 2^59) (hn : ∀ j, |n j| ≤ 17293822569102704580)
    (eq : ∀ j, (n j : ZMod RoundTie.P) = ((x j-y j : ℤ) : ZMod RoundTie.P)) :
    ∀ j, x j=y j+n j ∧ DiscreteRadius.code x d j=h j ∧ |x j|≤2^59 := by
  intro j
  have e := rounded' j
  have b : |x j| ≤ 2^59 := by
    have s : (h j)^2 ≤ Residue.energy h :=
      single_le_sum (f:=fun i => (h i)^2) (fun _ _ => sq_nonneg _) (mem_univ j)
    have a : |d*h j| ≤ 2^58 := by
      have sq : (d*h j)^2 ≤ 2^116 := by
        rw [mul_pow]
        exact (mul_le_mul_of_nonneg_left s (sq_nonneg d)).trans budget
      rw [abs_le]
      constructor <;> nlinarith only [sq]
    unfold DiscreteRadius.error at e
    rw [abs_le] at a ⊢
    omega
  exact ⟨update _ _ _ b (hy j) (hn j) (eq j),(nearest _ d _ hd).mpr e,b⟩

end Akita.FoldedPrefix
