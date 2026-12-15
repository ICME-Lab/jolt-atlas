import Akita.WalshDistance
import Akita.Signs

/-! I0318. Two-sided tails with both signs and lanes drawn uniformly.
The two populations can have different energy and magnitude limits. -/
namespace Akita.OrbitMoments
open Finset Real
noncomputable section
variable {I K J : Type} [Fintype I] [Fintype J] [Fintype K]

private theorem series (x : ℝ) :
    HasSum (fun n : ℕ => x^(2*(n+1)) / ((2*(n+1)).factorial : ℝ)) (cosh x-1) := by
  simpa using (hasSum_nat_add_iff' 1).mpr (Real.hasSum_cosh x)

private theorem offset (x : ℝ) : 0 ≤ cosh x - 1 := by
  rw [← (series x).tsum_eq]
  refine tsum_nonneg fun n => ?_
  rw [pow_mul]
  positivity

/--
id: F2262
from: [I0318, E02508, E02513]
keywords: [cosh, moment generating function, signed lane, energy, positive series]

The line between squared magnitudes zero and M² majorizes the
signed exponential moment, including negative parameters.
-/
theorem chord {z M : ℝ} (hm : 0 < M) (hz : |z| ≤ M) (t : ℝ) :
    cosh (t*z) ≤ 1 + z^2 * ((cosh (t*M)-1)/M^2) := by
  have h : (t*z)^2 ≤ (t*M)^2 := by
    simp only [mul_pow]
    exact mul_le_mul_of_nonneg_left (sq_le_sq' (abs_le.mp hz).1 (abs_le.mp hz).2) (sq_nonneg _)
  have b : M^2 * (cosh (t*z)-1) ≤ z^2 * (cosh (t*M)-1) := by
    refine hasSum_le (fun n => ?_) ((series _).mul_left _) ((series _).mul_left _)
    rw [← mul_div_assoc,← mul_div_assoc,pow_mul,pow_mul,pow_succ,pow_succ]
    apply div_le_div_of_nonneg_right _ (by positivity)
    calc
      _ = (M^2*z^2*t^2) * ((t*z)^2)^n := by ring
      _ ≤ (M^2*z^2*t^2) * ((t*M)^2)^n := by gcongr
      _ = _ := by ring
  rw [← mul_div_assoc,← sub_le_iff_le_add',le_div_iff₀ (by positivity),mul_comm]
  exact b

def envelope (M ρ t : ℝ) := 1 + ρ * (cosh (t*M)-1)
structure Limits (x : I → J → ℝ) (M ρ : ℝ) : Prop where
  pos : 0 < M
  frac : 0 ≤ ρ
  cap : ∀ i j, |x i j| ≤ M
  budget : ∑ i, ∑ j, x i j ^ 2 ≤ (Fintype.card I:ℝ) * Fintype.card J * ρ * M^2

def step (x : J → ℝ) (a : J × Bool) := if a.2 then x a.1 else -x a.1
def moment (x : J → ℝ) (t : ℝ) := ∑ a, exp (t * step x a)
def value (x : I → J → ℝ) (a : I → J × Bool) := ∑ i, step (x i) (a i)

private theorem positive (x : J → ℝ) (t : ℝ) : 0 ≤ moment x t :=
  sum_nonneg fun _ _ => exp_nonneg _

/--
id: F2263
from: [I0318, E02513]
keywords: [signed shift, lane, exponential moment, cosh]

Each wrapped sign can be absorbed into the two choices on its lane.
-/
theorem pair (x : J → ℝ) (t : ℝ) : moment x t = 2 * ∑ j, cosh (t*x j) := by
  rw [moment,Fintype.sum_prod_type,mul_sum]
  exact sum_congr rfl fun j _ => by simp [step,Real.cosh_eq]; ring

/--
id: F2264
from: [I0318, F2262, F2263, E02513]
keywords: [total energy, arithmetic mean, moment generating function, bounded range]

Sum the moments using one global squared budget inside a population.
-/
theorem total {x : I → J → ℝ} {M ρ : ℝ} (hx : Limits x M ρ) (t : ℝ) :
    ∑ i, moment (x i) t ≤
      (Fintype.card I:ℝ) * (Fintype.card (J × Bool) * envelope M ρ t) := by
  have hm := hx.pos
  let f := (cosh (t*M)-1)/M^2
  have hf : 0 ≤ f := div_nonneg (offset _) (sq_nonneg _)
  simp only [pair,← mul_sum]
  calc
    _ ≤ 2 * ∑ i, ∑ j, (1 + (x i j)^2 * f) := by
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      exact sum_le_sum fun i _ => sum_le_sum fun j _ => chord hm (hx.cap i j) t
    _ = 2 * ((Fintype.card I:ℝ)*Fintype.card J + (∑ i, ∑ j, x i j ^ 2) * f) := by
      simp [sum_add_distrib,← sum_mul]
    _ ≤ 2 * ((Fintype.card I:ℝ)*Fintype.card J +
        ((Fintype.card I:ℝ)*Fintype.card J * ρ * M^2) * f) := by
      gcongr
      exact hx.budget
    _ = _ := by
      simp only [Fintype.card_prod,Fintype.card_bool,Nat.cast_mul,Nat.cast_ofNat,f,envelope]
      field_simp

private theorem am (x : I → ℝ) (pos : ∀ i, 0 ≤ x i) (C : ℝ)
    (h : ∑ i, x i ≤ Fintype.card I * C) : ∏ i, x i ≤ C ^ Fintype.card I := by
  by_cases z : Fintype.card I = 0
  · have := Fintype.card_eq_zero_iff.mp z
    simp
  have hp : (0:ℝ) < Fintype.card I := by exact_mod_cast Nat.pos_of_ne_zero z
  have a := Real.geom_mean_le_arith_mean univ (fun _ : I => (1:ℝ)) x
    (fun _ _ => zero_le_one) (by simpa using hp) (fun i _ => pos i)
  simp only [sum_const,card_univ,nsmul_eq_mul,mul_one,rpow_one,one_mul] at a
  have e := a.trans ((div_le_iff₀ hp).mpr (by rwa [mul_comm C]))
  have u : 0 ≤ ∏ i, x i := prod_nonneg fun i _ => pos i
  have b := pow_le_pow_left₀ (Real.rpow_nonneg u _) e (Fintype.card I)
  rwa [Real.rpow_inv_natCast_pow u z] at b

/--
id: F2265
from: [I0318, F2264, E02513]
keywords: [AM-GM, exponential moment, lane sampling, signed coefficient]

No extra factor for the number of lanes enters the normalized bound.
-/
theorem population {x : I → J → ℝ} {M ρ : ℝ} (hx : Limits x M ρ) (t : ℝ) :
    (∏ i, moment (x i) t) ≤
      (Fintype.card (J × Bool) * envelope M ρ t) ^ Fintype.card I :=
  am _ (fun _ => positive _ _) _ (total hx t)

variable [DecidableEq I] [DecidableEq K]

/--
id: F2266
from: [I0318, F0045, E02513]
keywords: [independent labels, product tape, moment generating function]

Exact exponential sum when every draw gets an independent pair.
-/
theorem factor (x : I → J → ℝ) (t : ℝ) :
    (∑ a, exp (t * value x a)) = ∏ i, moment (x i) t := by
  unfold moment
  rw [Fintype.prod_sum (κ := fun _ => J × Bool)]
  simp only [value,mul_sum,Real.exp_sum]

abbrev Tape (I K J : Type) := I ⊕ K → J × Bool

/--
id: F2267
from: [I0318, F2265, F2266, E02513]
keywords: [two populations, Walsh projection, direct projection, moment bound]

Original and transformed terms may use unrelated caps and variances.
-/
theorem mixed {x : I → J → ℝ} {y : K → J → ℝ} {M ρ N σ : ℝ}
    (hx : Limits x M ρ) (hy : Limits y N σ) (t : ℝ) :
    (∑ a, exp (t * value (Sum.elim x y) a)) ≤
      Fintype.card (Tape I K J) *
      (envelope M ρ t ^ Fintype.card I * envelope N σ t ^ Fintype.card K) := by
  rw [factor,Fintype.prod_sum_type]
  have h : 0 ≤ envelope M ρ t := add_nonneg zero_le_one (mul_nonneg hx.frac (offset _))
  calc
    _ ≤ (Fintype.card (J × Bool) * envelope M ρ t)^Fintype.card I *
        (Fintype.card (J × Bool) * envelope N σ t)^Fintype.card K :=
      mul_le_mul (population hx t) (population hy t)
        (prod_nonneg fun _ _ => positive _ _) (by positivity)
    _ = _ := by
      simp only [Tape,Fintype.card_fun,Fintype.card_sum,Nat.cast_pow]
      rw [pow_add,mul_pow,mul_pow]
      ring

/--
id: F2268
from: [I0318, F0046, F2267, E02513]
keywords: [two-sided Chernoff, honest completeness, Walsh projection, signed lane]

Bound any bad subset of tapes for one output. The tapes for distinct
outputs can coincide. No reroll is part of this experiment.
-/
theorem tail {x : I → J → ℝ} {y : K → J → ℝ} {M ρ N σ t : ℝ}
    (hx : Limits x M ρ) (hy : Limits y N σ) (ht : 0 ≤ t) (L : ℝ)
    (bad : Finset (Tape I K J)) (large : ∀ a ∈ bad, L ≤ |value (Sum.elim x y) a|) :
    (bad.card:ℝ) * exp (t*L) ≤ 2 * Fintype.card (Tape I K J) *
      (envelope M ρ t ^ Fintype.card I * envelope N σ t ^ Fintype.card K) := by
  let v := value (Sum.elim x y)
  have both (a) (ha : a ∈ bad) : exp (t*L) ≤ exp (t*v a)+exp (-t*v a) := by
    rcases le_abs.mp (large a ha) with h | h
    · exact le_add_of_le_of_nonneg (exp_le_exp.mpr (mul_le_mul_of_nonneg_left h ht)) (exp_nonneg _)
    · apply le_add_of_nonneg_of_le (exp_nonneg _)
      rw [neg_mul,← mul_neg]
      exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left h ht)
  calc
    _ = ∑ _ ∈ bad, exp (t*L) := by rw [sum_const,nsmul_eq_mul]
    _ ≤ ∑ a ∈ bad, (exp (t*v a)+exp (-t*v a)) := sum_le_sum both
    _ ≤ ∑ a, (exp (t*v a)+exp (-t*v a)) :=
      sum_le_sum_of_subset_of_nonneg (subset_univ _)
        (fun _ _ _ => add_nonneg (exp_nonneg _) (exp_nonneg _))
    _ ≤ _ := by
      rw [sum_add_distrib,mul_assoc 2,two_mul]
      have alt := mixed hx hy (-t)
      have flip (A B : ℝ) : envelope A B (-t) = envelope A B t := by
        simp [envelope]
      rw [flip,flip] at alt
      exact add_le_add (mixed hx hy t) alt

end
end Akita.OrbitMoments
