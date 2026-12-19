import Akita.Q4ProjectWork

/-! I0809. Sufficient work levels over the complete curve.
The condition on the remaining terms is evaluated at the
reduction's actual cost, not at the query count alone. -/
namespace Akita.Q4Threshold
open Q4Visits Q4ProjectWork Q4Guarded Finset Suffix
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048
set_option maxRecDepth 4096
variable {Ω A B : Type} [Fintype Ω] {s : Finset Ω} {e f : ℝ}
variable {v : Q4System.Mode} {fee : A → ℕ} {other : B → ℕ}
variable {g : Ω → History v fee} {j : Ω → History v other} {w n d k : ℕ}

/--
id: F6613
from: [I0809, F6605, F6610]
keywords: [short histories, exact integer threshold, rounding slack]

The additive verifier tail is less than half a field unit.
-/
theorem half : 2*tail≤1 := by
  rw [tail,← mul_div_assoc,div_le_iff₀ (by positivity),one_mul]
  exact_mod_cast (show 2*denom≤2^702 by decide)

/--
id: F6614
from: [I0809, F4081, F6610, F6613]
keywords: [full curve, external budget, time-success, positive work]

Turn the total price into a linear comparison. A single point
on the curve would not give this implication for other budgets.
-/
theorem level (h : costs s ((d:ℝ)*w+e+tail)) (hw : 1≤w)
    (extra : e≤(k:ℝ)*w) (fits : (2*(d+k)+1)*2^n≤2*denom) :
    bound (2^n) w s := by
  have a : (1:ℝ)≤w := by exact_mod_cast hw
  have b : (2*((d:ℝ)+k)+1)*(2:ℝ)^n≤2*denom := by exact_mod_cast fits
  have z : (0:ℝ)<2*denom := by exact_mod_cast (show 0<2*denom by decide)
  have c : 2*((d:ℝ)*w+e+tail)≤(2*((d:ℝ)+k)+1)*w := by
    linarith only [a,extra,half]
  have u : (s.card:ℝ)*(2:ℝ)^n≤(w:ℝ)*Fintype.card Ω := by
    apply le_of_mul_le_mul_left _ z
    calc
      _ = (2*((s.card:ℝ)*denom))*(2:ℝ)^n := by ring
      _ ≤ (2*(((d:ℝ)*w+e+tail)*Fintype.card Ω))*(2:ℝ)^n :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h (by norm_num)) (by positivity)
      _ = (2*((d:ℝ)*w+e+tail))*(Fintype.card Ω*(2:ℝ)^n) := by ring
      _ ≤ ((2*((d:ℝ)+k)+1)*w)*(Fintype.card Ω*(2:ℝ)^n) :=
        mul_le_mul_of_nonneg_right c (by positivity)
      _ = ((2*((d:ℝ)+k)+1)*(2:ℝ)^n)*((w:ℝ)*Fintype.card Ω) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right b (by positivity)
  unfold bound
  exact_mod_cast u

/--
id: F6615
from: [I0809, F6418, F6611, F6614]
keywords: [single proof, 100 bits, 120 bits, all other terms]

These are sufficient total allowances. In particular the
computational terms are not set to zero by the theorem.
-/
theorem one (h : Projection s g e) (u : ∀ x, (g x).asked.card≤w) (hw : 1≤w) :
    (e≤23*(w:ℝ) → bound (2^120) w s) ∧
    (e≤268435223*(w:ℝ) → bound (2^100) w s) := by
  have t : costs s (((232:ℕ):ℝ)*w+e+tail) := by simpa using single h u
  exact ⟨fun a => level (k:=23) t hw (by simpa using a) (by decide),
    fun a => level (k:=268435223) t hw (by simpa using a) (by decide)⟩

/--
id: F6616
from: [I0809, F6612, F6614]
keywords: [paired proof, 121 bits, 120 bits, 100 bits, averaged terms]

The 121-bit statistical comparison has less margin for common
terms. Half the visit coefficient does not halve setup distance.
-/
theorem two (a : Projection s g e) (b : Projection s j f)
    (u : ∀ x, (g x).asked.card+(j x).asked.card≤w) (hw : 1≤w) :
    ((e+f)/2≤11*(w:ℝ) → bound (2^121) w s) ∧
    ((e+f)/2≤139*(w:ℝ) → bound (2^120) w s) ∧
    ((e+f)/2≤268435339*(w:ℝ) → bound (2^100) w s) := by
  have t : costs s (((116:ℕ):ℝ)*w+(e+f)/2+tail) := by simpa using pair a b u
  exact ⟨fun r => level (k:=11) t hw (by simpa using r) (by decide),
    fun r => level (k:=139) t hw (by simpa using r) (by decide),
    fun r => level (k:=268435339) t hw (by simpa using r) (by decide)⟩

end
end Akita.Q4Threshold
