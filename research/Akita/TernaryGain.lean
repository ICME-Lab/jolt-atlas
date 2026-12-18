import Akita.WeightProjection

/-! I0711. The scalar test uses one coordinate product and
a multiplier applied to a whole row. -/
namespace Akita.TernaryGain
open Finset MvPolynomial SignedCount TernaryProduct MirrorScore MirrorMix
noncomputable section
variable {I J F : Type*} [Fintype I] [Fintype J] [Field F] {n : ℕ}

def run (w : Word n) (ρ : Fin n → F) (y h k : J → F) (u v : F) :=
  let A := eval ρ (TernaryProduct.factor F w 2)
  let B := eval ρ (TernaryProduct.factor F w 0)
  let C := eval ρ (TernaryProduct.factor F w 1)
  C * ((∑ j, gate A B (y j) (h j) (k j))-combine A B u v)

def charge (p : I → Word n) (y h k : I → J → F) (u v : I → F) (c : F) (ρ : Fin n → F) :=
  (∑ i, run (p i) ρ (y i) (h i) (k i) (u i) (v i))-c*eval ρ (centre F n)

/--
id: F5267
from: [I0709, I0711, F5205, F5206, F5255, F5256, E05071]
keywords: [paired gains, row multiplier, product of linear forms, ternary code]

One row contributes both residuals and its share of the central term.
The unused-variable product can be delayed until after the row sum.
-/
theorem line (w : Word n) (ρ : Fin n → F) (y h k : J → F) (u v : F) :
    run w ρ y h k u v =
      ((gain y h-u)*eval ρ (TernaryProduct.left F w)+
       (gain y k-v)*eval ρ (TernaryProduct.right F w))+energy h*eval ρ (centre F n) := by
  simp only [run,MirrorScore.row]
  simp only [combine,TernaryProduct.left,TernaryProduct.right,
    ← (three F w).1,map_mul,map_add,map_neg,map_pow]
  ring

/--
id: F5268
from: [I0709, I0711, F5207, F5263, F5267, E05071]
keywords: [one product, aggregate guard, two scores, weighted residuals]

Subtracting the pooled target once yields exactly the weighted test.
-/
theorem residual (p : I → Word n) (y h k : I → J → F) (u v : I → F) (c : F) (ρ : Fin n → F) :
    charge p y h k u v c ρ =
      WeightProjection.check (TernaryProduct.left F ∘ p) (TernaryProduct.right F ∘ p)
        (centre F n) (fun i => gain (y i) (h i)-u i) (fun i => gain (y i) (k i)-v i)
        ((∑ i, energy (h i))-c) ρ := by
  simp only [charge,line,WeightProjection.check,Function.comp_apply,sum_add_distrib,← sum_mul]
  ring

/--
id: F5269
from: [I0709, I0711, F5208, F5265, F5268, E05071]
keywords: [correct output, honest targets, ternary projection]

Correct equalities imply acceptance at every evaluation point.
-/
theorem honest (p : I → Word n) (y h k : I → J → F) (u v : I → F) (c : F)
    (ok : exactData y h k u v c) (ρ : Fin n → F) : charge p y h k u v c ρ=0 := by
  rw [residual]
  exact WeightProjection.honest _ _ _ _ _ _ ((MirrorScore.clear _ _ _ _ _ _).mpr ok) ρ

/--
id: F5270
from: [I0709, I0711, F5208, F5210, F5258, F5266, F5268, E05072]
keywords: [fixed errors, alphabet fraction, ternary projection, paired gains]

For a valid degree budget the one-product test has the same
finite-grid guarantee as the formal polynomial.
-/
theorem count [DecidableEq F] (p : I → Word n) (d : ℕ) (ok : SharpProduct.built I F d p)
    (y h k : I → J → F) (u v : I → F) (c : F)
    (bad : ¬exactData y h k u v c) (S : Finset F) :
    #{ρ ∈ Fintype.piFinset (fun _ : Fin n => S) | charge p y h k u v c ρ=0} /
      (#S^n : ℚ≥0) ≤ (d : ℚ≥0) / #S := by
  simp only [residual]
  exact WeightProjection.risk _ _ _ d ok.1 ok.2.2 _ _ _
    (mt (MirrorScore.clear _ _ _ _ _ _).mp bad) S

end
end Akita.TernaryGain
