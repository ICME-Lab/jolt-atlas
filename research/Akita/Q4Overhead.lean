import Akita.Q4Admission

/-! I0812. Bound the change in probability mass without
computing powers of enormous natural numbers. -/
namespace Akita.Q4Overhead
open RoundTie Q4Admission
noncomputable section
set_option exponentiation.threshold 2048

def factor : ℝ := 1+1/2^40
def slope : ℝ := 1/2^64

/--
id: F6720
from: [I0812, F6716, F6719]
keywords: [multiplicative setup transfer, fixed width, one coefficient]

An extra quotient at most accounts for one whole field
per coefficient. This bound holds at every width above 127.
-/
theorem cell (w : ℕ) (hw : 128≤w) :
    (cells w:ℝ)/2^w≤1+slope := by
  have c : cells w≤2^w+P := by
    rw [cells,room,mul_add,mul_one]
    exact Nat.add_le_add_right (Nat.mul_div_le _ _) _
  have p : P*2^64≤2^w :=
    le_trans (by decide : P*2^64≤2^128) (Nat.pow_le_pow_right (by decide) hw)
  have u : (cells w:ℝ)≤2^w+(P:ℝ) := by exact_mod_cast c
  have h : (P:ℝ)*2^64≤2^w := by exact_mod_cast p
  rw [div_le_iff₀ (by positivity)]
  unfold slope
  linarith only [u,h]

/--
id: F6721
from: [I0812, F6720]
keywords: [Bernoulli inequality, finite prefix, algebraic tail bound]

An elementary bound for a whole prefix. The correction
to one is linear in the number of coordinates.
-/
theorem sweep (δ : ℝ) (h : 0≤δ) (n : ℕ) :
    (1+δ)^n*(1-n*δ)≤1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ,pow_succ,mul_assoc]
    have b : (1+δ)*(1-((n:ℝ)+1)*δ)≤1-(n:ℝ)*δ := by
      linarith only [show 0≤((n:ℝ)+1)*δ^2 by positivity]
    exact (mul_le_mul_of_nonneg_left b (by positivity)).trans ih

/--
id: F6722
from: [I0812, F6709, F6720, F6721]
keywords: [fixed-width sampler, prefix reduction, exact ratio, common setup]

The unconditional loss multiplier for a flat prefix of the
required size is at most one plus 2 to the minus 40.
-/
theorem overhead (w n : ℕ) (hw : 128≤w) (hn : n≤Q4SetupPrefix.n) :
    ((cells w:ℝ)/2^w)^n≤factor := by
  refine le_trans (pow_le_pow_left₀ (by positivity) (cell w hw) n) ?_
  have v : (n:ℝ)≤2^23 := by exact_mod_cast hn
  have y := sweep slope (by unfold slope; positivity) n
  have t : 1-(1:ℝ)/2^41≤1-(n:ℝ)*slope := by unfold slope; linarith only [v]
  have g : (1+slope)^n*(1-1/2^41)≤1 :=
    (mul_le_mul_of_nonneg_left t (by unfold slope; positivity)).trans y
  apply le_of_mul_le_mul_right _ (by norm_num : (0:ℝ)<1-1/2^41)
  exact g.trans (by norm_num [factor])

/--
id: F6723
from: [I0812, F6719, F6722]
keywords: [full tapes, uniform seed, multiplicative denominator, auxiliary randomness]

The finite denominator inequality applies after including
all other random choices, even those unused on a rejected trial.
-/
theorem cardinal (w n : ℕ) (hw : 128≤w) (hn : n≤Q4SetupPrefix.n)
    (Z : Type) [Fintype Z] :
    (Fintype.card (Trial w n Z):ℝ)≤factor*Fintype.card (RealTape w n Z) := by
  have t := overhead w n hw hn
  rw [div_pow,div_le_iff₀ (by positivity)] at t
  rw [(sizes w n Z).2,(sizes w n Z).1]
  push_cast
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right t (by positivity)

end
end Akita.Q4Overhead
