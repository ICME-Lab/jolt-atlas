import Akita.Q4Measure

/-! I0812. Preserve the integer budgets of F6615–F6616 even
after changing the setup law. All e are in field units. -/
namespace Akita.Q4Budget
open Q4Measure Q4Overhead Q4Visits Q4ProjectWork Q4Guarded Q4Admission Suffix
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048
set_option maxRecDepth 4096
variable {Ω : Type} [Fintype Ω] {s : Finset Ω} {d Q k n : ℕ} {e : ℝ}

/--
id: F6728
from: [I0812, F6613, F6722, F6725]
keywords: [denominator rounding, setup overhead, additive tail, half field unit]

A quarter unit absorbs the increase on the comparison
terms at the specified slopes. A second quarter covers the
short histories at any positive prover budget.
-/
theorem slack (u : 1≤Q) (m : k≤2^38) (v : e≤(k:ℝ)*Q) :
    factor*e+tail≤((k:ℝ)+1/2)*Q := by
  have h : (1:ℝ)≤Q := by exact_mod_cast u
  have t : 4*tail≤1 := by
    rw [tail,← mul_div_assoc,div_le_iff₀ (by positivity),one_mul]
    exact_mod_cast (show 4*denom≤2^702 by decide)
  have g : (k:ℝ)*Q≤2^38*Q :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast m) (by positivity)
  unfold factor
  linarith only [h,t,g,v]

/--
id: F6729
from: [I0812, F6614, F6728]
keywords: [work ratio, field size, setup coefficient, integer budget]

This is an implication for each positive budget separately.
It takes the actual comparison bounds as inputs.
-/
theorem level (h : costs s ((d:ℝ)*Q+factor*e+tail)) (u : 1≤Q)
    (m : k≤2^38) (v : e≤(k:ℝ)*Q) (r : (2*(d+k)+1)*2^n≤2*denom) :
    bound (2^n) Q s := by
  have a := slack u m v
  have b : (2*((d:ℝ)+k)+1)*(2:ℝ)^n≤2*denom := by exact_mod_cast r
  have z : (0:ℝ)<2*denom := by exact_mod_cast (show 0<2*denom by decide)
  have t : (s.card:ℝ)*denom ≤ ((d:ℝ)+k+1/2)*(Q*Fintype.card Ω) := by
    rw [← mul_assoc]
    exact h.trans (mul_le_mul_of_nonneg_right (by linarith only [a]) (by positivity))
  have g : (s.card:ℝ)*2^n≤(Q:ℝ)*Fintype.card Ω := by
    apply le_of_mul_le_mul_left _ z
    calc
      _ = 2*((s.card:ℝ)*denom)*2^n := by ring
      _ ≤ 2*(((d:ℝ)+k+1/2)*(Q*Fintype.card Ω))*2^n :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left t (by norm_num)) (by positivity)
      _ = ((2*((d:ℝ)+k)+1)*2^n)*(Q*Fintype.card Ω) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right b (by positivity)
  unfold bound
  exact_mod_cast g

variable {w l : ℕ} {Z A : Type} [Fintype Z] {v : Q4System.Mode} {fee : A → ℕ}
  {g : RealTape w l Z → History v fee} {f : Finset (RealTape w l Z)}
  (hw : 128≤w) (hn : l≤Q4SetupPrefix.n) (h : Prefix f g e)
include hw hn h

/--
id: F6730
from: [I0812, F6615, F6726, F6729]
keywords: [single proof, 120 bits, 100 bits, conditional work]

Use the uniform comparison terms at the cost of the
modified algorithm, including the auxiliary admission test.
-/
theorem single (u : 1≤Q) (a : ∀ x, (g x).asked.card≤Q) :
    (e≤23*(Q:ℝ) → bound (2^120) Q f) ∧
    (e≤268435223*(Q:ℝ) → bound (2^100) Q f) := by
  have t : costs f (((232:ℕ):ℝ)*Q+factor*e+tail) := by
    simpa using Q4Measure.single f g e hw hn h Q a
  exact ⟨fun b => level (k:=23) t u (by decide) (by simpa using b) (by decide),
    fun b => level (k:=268435223) t u (by decide) (by simpa using b) (by decide)⟩

/--
id: F6731
from: [I0812, F6616, F6727, F6729]
keywords: [shared lead, paired proof, 121 bits, 120 bits, 100 bits]

The setup is common to the two domains. Either can be
selected for comparison before extraction.
-/
theorem pair {B : Type} {other : B → ℕ} {j : RealTape w l Z → History v other}
    {y : ℝ} (p : Prefix f j y) (u : 1≤Q)
    (a : ∀ x, (g x).asked.card+(j x).asked.card≤Q) :
    ((e+y)/2≤11*(Q:ℝ) → bound (2^121) Q f) ∧
    ((e+y)/2≤139*(Q:ℝ) → bound (2^120) Q f) ∧
    ((e+y)/2≤268435339*(Q:ℝ) → bound (2^100) Q f) := by
  have t : costs f (((116:ℕ):ℝ)*Q+factor*((e+y)/2)+tail) := by
    simpa using Q4Measure.pair f g e hw hn h j y p Q a
  exact ⟨fun b => level (k:=11) t u (by decide) (by simpa using b) (by decide),
    fun b => level (k:=139) t u (by decide) (by simpa using b) (by decide),
    fun b => level (k:=268435339) t u (by decide) (by simpa using b) (by decide)⟩

end
end Akita.Q4Budget
