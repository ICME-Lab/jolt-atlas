import Akita.DeltaForgetting
import Mathlib.Analysis.Complex.ExponentialBounds

/-! I0420. Detect a permanent reset from the registered coefficients. -/
namespace Akita.GateReset
open Real Finset Readback DeltaEnergy
noncomputable section

/--
id: F2813
from: [I0420]
keywords: [Qwen4, gated residual, normalized input, Cauchy Schwarz, projection bound]

A stream with a small gain-weighted projection has bounded contribution
for every RMS-normalized direction and every bounded mixing gate.
-/
theorem stream {I : Type*} [Fintype I] (a w x g : I → ℝ)
    (bound : 144*2048*∑ i, (a i * (1+w i))^2 ≤ 1)
    (norm : ∑ i, (x i)^2 ≤ 2048) (mask : ∀ i, |g i| ≤ 1) :
    |∑ i, a i * (1+w i) * (g i*x i)| ≤ 1/12 := by
  have mag : ∑ i, (g i*x i)^2 ≤ 2048 := by
    refine le_trans (sum_le_sum fun i _ => ?_) norm
    have p := pow_le_pow_left₀ (abs_nonneg _) (mask i) 2
    rw [sq_abs,one_pow] at p
    rw [mul_pow]
    simpa using mul_le_mul_of_nonneg_right p (sq_nonneg (x i))
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun i => a i*(1+w i)) (fun i => g i*x i)
  have e := cs.trans (mul_le_mul_of_nonneg_left mag (sum_nonneg fun _ _ => sq_nonneg _))
  rw [abs_le]
  constructor <;> nlinarith only [bound,e]

/--
id: F2814
from: [I0420]
keywords: [four streams, gated residual, projection, mean]

Averaging four projected streams preserves their absolute bound.
-/
theorem mix (f : Fin 4 → ℝ) (lim : ∀ j, |f j| ≤ 1/12) :
    |(∑ j, f j)/4| ≤ 1/12 := by
  have h := (abs_sum_le_sum_abs f univ).trans (sum_le_sum (s:=univ) fun j _ => lim j)
  norm_num at h
  rw [abs_div]
  norm_num
  linarith

/--
id: F2815
from: [I0420]
keywords: [exponential, rational lower bound, log decay]

A small rational power suffices at the observed lower end of the rate.
-/
theorem fast (x : ℝ) (h : 4.59 ≤ x) : 97 ≤ exp x := by
  have chip := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 0.43/8+1) (add_one_le_exp _) 8
  rw [← Real.exp_nat_mul] at chip
  have h2 : exp ((6:ℕ)*log 2) = 64 := by rw [exp_nat_mul,exp_log (by norm_num)]; norm_num
  calc
    (97:ℝ) ≤ 64*(0.43/8+1)^8 := by norm_num
    _ ≤ 64*exp ((8:ℕ)*(0.43/8)) := by gcongr
    _ = exp ((6:ℕ)*log 2+(8:ℕ)*(0.43/8)) := by rw [exp_add,h2]
    _ ≤ exp x := exp_le_exp.mpr (by norm_num; linarith [log_two_lt_d9])

/--
id: F2816
from: [I0420]
keywords: [softplus, analytic bound, log decay, sigmoid]

At the limiting preactivation the softplus factor still exceeds 0.23.
-/
theorem soft (t : ℝ) (h : -1.342 ≤ t) : 0.23 ≤ log (1+exp t) := by
  have tiny : 0.26 ≤ exp t := by
    have e := (add_one_le_exp (t+log 2+log 2))
    rw [exp_add,exp_add,exp_log (by norm_num : (2:ℝ)>0)] at e
    linarith [log_two_gt_d9]
  have u := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ -0.23/32+1) (add_one_le_exp _) 32
  rw [← exp_nat_mul,show (↑(32:ℕ):ℝ)*(-0.23/32) = -0.23 by norm_num,exp_neg] at u
  have ub : exp 0.23 ≤ 1.26 := by
    have j : (1.26:ℝ)⁻¹ ≤ (exp 0.23)⁻¹ := le_trans (by norm_num) u
    exact (inv_le_inv₀ (by norm_num : (0:ℝ)<1.26) (exp_pos _)).mp j
  exact (le_log_iff_exp_le (by positivity)).mpr (by linarith)

/--
id: F2817
from: [I0420, F2815, F2816]
keywords: [Gated DeltaNet, contraction, log decay, permanent reset, gate bias]

Both registered sets of constants force at least 32 bits of forgetting.
-/
theorem forget (A d a : ℝ) (proj : |a| ≤ 1/12)
    (test : (4.59 ≤ A ∧ -1.342 ≤ d-1/12) ∨ (4.3 ≤ A ∧ 0 ≤ d-1/12)) :
    32*log 2 ≤ exp A*log (1+exp (a+d)) := by
  rw [abs_le] at proj
  rcases test with ha|ha
  · have u := fast A ha.1
    have v := soft (a+d) (by linarith)
    have e := mul_le_mul u v (by norm_num) (exp_pos _).le
    linarith [log_two_lt_d9]
  · have u : 64 ≤ exp A := calc
      (64:ℝ) = exp ((6:ℕ)*log 2) := by rw [exp_nat_mul,exp_log (by norm_num)]; norm_num
      _ ≤ exp A := exp_le_exp.mpr (by norm_num; linarith [log_two_lt_d9])
    have p : (1:ℝ) ≤ exp (a+d) := one_le_exp_iff.mpr (by linarith)
    have v : log 2 ≤ log (1+exp (a+d)) :=
      Real.log_le_log (by norm_num) (by linarith)
    exact mul_le_mul (by linarith) v (by linarith [log_two_gt_d9]) (exp_pos _).le

/--
id: F2818
from: [I0420]
keywords: [Gated DeltaNet, exponential decay, binary precision]

The log bound gives a uniform contraction multiplier.
-/
theorem decay (z : ℝ) (h : 32*log 2 ≤ z) :
    |exp (-z)| ≤ 1/4294967296 := by
  rw [abs_of_pos (exp_pos _)]
  calc
    _ ≤ exp (-((32:ℕ)*log 2)) := exp_le_exp.mpr (by norm_num; linarith)
    _ = _ := by rw [exp_neg,exp_nat_mul,exp_log (by norm_num)]; norm_num

/--
id: F2819
from: [I0420]
keywords: [integer clock, log gate, exponent jump, finite history]

A rounded clock with at least thirteen bits of advance expires the entire W=12 prefix.
-/
theorem jump (a f d : ℕ) (hf : 0 < f) (step : f*13 ≤ d) :
    a/f+12 < (a+d)/f := by
  have b : a/f+13 = (a+f*13)/f := (Nat.add_mul_div_left a 13 hf).symm
  have v : (a+f*13)/f ≤ (a+d)/f := Nat.div_le_div_right (by omega)
  omega

variable {I : Type*} [Fintype I]

/--
id: F2820
from: [I0420, F2695]
keywords: [forgotten state, Gated DeltaNet, real recurrence, error bound]

One reset differs from the unmodified step by at most the decayed input norm.
-/
theorem single (x k : I → ℝ) (a b f V : ℝ) (small : |a| ≤ 1/4294967296)
    (gate : 0 ≤ b) (key : b*DeltaEnergy.sq k ≤ 1)
    (old : DeltaEnergy.sq x ≤ (V+V/4294967295)^2) :
    DeltaEnergy.sq (write (scale a x) k b f - write 0 k b f) ≤ (V/4294967295)^2 := by
  have h := DeltaForgetting.common (scale a x) 0 k b f gate key
  rw [sub_zero] at h
  have e : DeltaEnergy.sq (scale a x) = a^2*DeltaEnergy.sq x := by
    unfold DeltaEnergy.sq scale
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [e] at h
  have tiny := pow_le_pow_left₀ (abs_nonneg _) small 2
  rw [sq_abs] at tiny
  apply h.trans
  calc
    _ ≤ (1/4294967296:ℝ)^2*(V+V/4294967295)^2 :=
      mul_le_mul tiny old (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
    _ = _ := by ring

/--
id: F2821
from: [I0420, F2694, F2820]
keywords: [Gated DeltaNet, state truncation, uniform bound, long context]

For the same keys and drives the state error is independent of sequence length.
-/
theorem allSteps (x k : ℕ → I → ℝ) (a b f : ℕ → ℝ) (V : ℝ) (T : ℕ)
    (start : x 0=0) (hv : 0 ≤ V)
    (step : ∀ i < T, |a i| ≤ 1/4294967296 ∧ 0 ≤ b i ∧ b i*DeltaEnergy.sq (k i) ≤ 1 ∧
      DeltaEnergy.sq (write 0 (k i) (b i) (f i)) ≤ V^2 ∧
      x (i+1) = write (scale (a i) (x i)) (k i) (b i) (f i)) :
    ∀ i < T, DeltaEnergy.sq (x (i+1) - write 0 (k i) (b i) (f i)) ≤ (V/4294967295)^2 := by
  have inv (n : ℕ) (hn : n ≤ T) : DeltaEnergy.sq (x n) ≤ (V+V/4294967295)^2 := by
    induction n with
    | zero => simp [start,DeltaEnergy.sq,sq_nonneg]
    | succ i ih =>
      obtain ⟨h,g,r,v,e⟩ := step i hn
      have u := single (x i) (k i) (a i) (b i) (f i) V h g r (ih (by omega))
      rw [← e] at u
      have z : DeltaEnergy.sq (write 0 (k i) (b i) (f i) - x (i+1)) ≤
          (V/4294967295)^2 := by
        rwa [← neg_sub,show ∀ y : I → ℝ, DeltaEnergy.sq (-y) = DeltaEnergy.sq y from
          fun y => by simp [DeltaEnergy.sq]]
      have t := DeltaForgetting.triangle _ _ V _ hv (by positivity) v z
      simpa using t
  intro i hi
  obtain ⟨h,g,r,_,e⟩ := step i hi
  rw [e]
  exact single (x i) (k i) (a i) (b i) (f i) V h g r (inv i hi.le)

/--
id: F2822
from: [I0420]
keywords: [rank one, same position, integer gate, projection, local read]

The only surviving read after reset is one dot product times the gated value.
-/
theorem localRead {R : Type*} [CommRing R] (q k : I → R) (b u D : R) :
    ∑ i, q i*(D*k i*(b*u)) = D*(∑ i, q i*k i)*(b*u) := by
  rw [mul_sum,sum_mul]
  exact sum_congr rfl fun i _ => by ring

/--
id: F2823
from: [I0420, F2819]
keywords: [rounded clock, integer gate, log decay, reset]

A nearest grid increment for the certified forgetting rate always expires history.
-/
theorem clock (z : ℝ) (a f d : ℕ) (hf : 0 < f)
    (h : 32*log 2 ≤ z) (tick : (f:ℝ)*(z/log 2) - d ≤ 1/2) :
    a/f+12 < (a+d)/f := by
  apply jump a f d hf
  have pos : 0 < log 2 := by linarith [log_two_gt_d9]
  have rate : 32 ≤ z/log 2 := (le_div_iff₀ pos).mpr h
  have lf : (1:ℝ) ≤ f := by exact_mod_cast hf
  have goal : (f:ℝ)*13 ≤ d := by nlinarith
  exact_mod_cast goal

/--
id: F2824
from: [I0420]
keywords: [Gated DeltaNet, query normalization, column error, read error]

In a 128-wide head the query scale cancels the number of value columns.
-/
theorem read (x : Fin 128 → I → ℝ) (q : I → ℝ) (w : ℝ)
    (scaleQ : DeltaEnergy.sq q ≤ 1/128)
    (cap : ∀ j, DeltaEnergy.sq (x j) ≤ w^2) :
    DeltaEnergy.sq (fun j => dot q (x j)) ≤ w^2 := by
  calc
    _ ≤ ∑ _ : Fin 128, (1/128:ℝ)*w^2 := by
      refine sum_le_sum fun j _ => ?_
      exact (sum_mul_sq_le_sq_mul_sq univ q (x j)).trans
        (mul_le_mul scaleQ (cap j) (sum_nonneg fun _ _ => sq_nonneg _) (by norm_num))
    _ = _ := by norm_num; ring

/--
id: F2825
from: [I0420]
keywords: [RMSNorm, perturbation, Lipschitz, energy, denominator product]

The product of the two RMS denominators gives a data-dependent error bound.
-/
theorem rms (x y : I → ℝ) (a b n e : ℝ) (pa : 0 < a) (pb : 0 < b)
    (pn : 0 < n) (pe : 0 ≤ e)
    (hx : DeltaEnergy.sq x = n*(a^2-e)) (hy : DeltaEnergy.sq y = n*(b^2-e)) :
    let err := DeltaEnergy.sq (fun i => x i/a-y i/b)
    e*err ≤ a*b*err ∧ a*b*err ≤ DeltaEnergy.sq (x-y) := by
  dsimp only
  have eq (i : I) : a*b*((x i-y i)^2-a*b*(x i/a-y i/b)^2) =
      (a*b-b^2)*(x i)^2+(a*b-a^2)*(y i)^2 := by
    field_simp
    ring
  have total := sum_congr (s₁:=(univ : Finset I)) rfl (fun i _ => eq i)
  simp only [sum_sub_distrib,sum_add_distrib,← mul_sum] at total
  unfold DeltaEnergy.sq at *
  simp only [Pi.sub_apply]
  rw [hx,hy] at total
  have x0 : 0 ≤ ∑ i, (x i)^2 := sum_nonneg fun _ _ => sq_nonneg _
  have y0 : 0 ≤ ∑ i, (y i)^2 := sum_nonneg fun _ _ => sq_nonneg _
  have x1 : e ≤ a^2 := by nlinarith
  have y1 : e ≤ b^2 := by nlinarith
  have lower : e ≤ a*b := by rcases le_total a b with h|h <;> nlinarith
  refine ⟨mul_le_mul_of_nonneg_right lower (sum_nonneg fun _ _ => sq_nonneg _),?_⟩
  apply le_of_mul_le_mul_left _ (show 0 < a*b by positivity)
  have term : 0 ≤ n*(a-b)^2*(a*b+e) := by positivity
  nlinarith only [total,term]

/--
id: F2826
from: [I0420]
keywords: [gated norm, read error, common gate, scale, diagonal map]

A fixed gate with magnitude at most one leaves only the largest output gain.
-/
theorem gated (x y g w : I → ℝ) (M : ℝ) (cap : ∀ i, |w i| ≤ M) (gate : ∀ i, |g i| ≤ 1) :
    DeltaEnergy.sq (fun i => w i*g i*x i-w i*g i*y i) ≤ M^2*DeltaEnergy.sq (x-y) := by
  unfold DeltaEnergy.sq
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  simp only [Pi.sub_apply]
  rw [← mul_sub,mul_pow]
  have c : |w i*g i| ≤ M := by
    rw [abs_mul]
    simpa using mul_le_mul (cap i) (gate i) (abs_nonneg _) ((abs_nonneg _).trans (cap i))
  have u := pow_le_pow_left₀ (abs_nonneg _) c 2
  rw [sq_abs] at u
  exact mul_le_mul_of_nonneg_right u (sq_nonneg _)

end
end Akita.GateReset
