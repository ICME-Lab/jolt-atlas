import Akita.BandEnergy
import Akita.WindowEnvelope
import Akita.PrimeClock

/-! I0555. A live prefix and two moments for the integer recurrent clock. -/
namespace Akita.LiveMoment
open Finset Readback BandEnergy WeakCheckpoint
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]

/--
id: F3742
from: [I0555, F3192, E03905]
keywords: [finite prefix, last band, terminal cancellation, exponent window]

The entering energy includes one more term than the outgoing energy.
-/
theorem incoming (w n : ℕ) (r : ℝ) (u : ℕ → ℝ) (hr : 0 ≤ r)
    (gap : r/2+r*(1/2)^(w+1)+(1/2)^(w+1) ≤ 1) :
    energy (n+1) (fun j => r * past w u j) ≤ energy n (fun j => u j + past w u j) := by
  let v := fun i => if i = n then -past w u n else u i
  have same (j : ℕ) (hj : j ≤ n) : past w v j = past w u j := by
    unfold past
    refine sum_congr rfl fun d _ => ?_
    unfold lag
    split
    · simp [v,show j-(d+1) ≠ n by omega]
    · rfl
  have e := history w (n+1) r v hr gap
  unfold energy at e ⊢
  rw [sum_range_succ (f := fun j => (v j + past w v j)^2),same n le_rfl,
    show v n = -past w u n by simp [v], neg_add_cancel, zero_pow (by decide : 2 ≠ 0), add_zero] at e
  refine le_trans (le_of_eq ?_) (e.trans (le_of_eq ?_))
  · exact sum_congr rfl fun j hj => by dsimp only; rw [same j (by have := mem_range.mp hj; omega)]
  · refine sum_congr rfl fun j hj => ?_
    have h := mem_range.mp hj
    rw [same j h.le, show v j = u j by simp [v,h.ne]]

/--
id: F3743
from: [I0555, F3742, E03906]
keywords: [live state, partial band, energy telescoping, Gated DeltaNet]

Keep the true state at an arbitrary stopping point and all charges
incurred so far, even when expiration increases the state norm locally.
-/
theorem live (w n : ℕ) (r : ℝ) (u : ℕ → I → ℝ) (z : I → ℝ) (cost budget : ℕ → ℝ)
    (hr : 0 ≤ r) (gap : r/2+r*(1/2)^(w+1)+(1/2)^(w+1) ≤ 1)
    (done : ∀ j ∈ range n,
      DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) + cost j ≤
      DeltaEnergy.sq (fun i => r * past w (fun e => u e i) j) + budget j)
    (part : DeltaEnergy.sq z + cost n ≤
      DeltaEnergy.sq (fun i => r * past w (fun e => u e i) n) + budget n) :
    DeltaEnergy.sq z + ∑ j ∈ range (n+1), cost j ≤ ∑ j ∈ range (n+1), budget j := by
  have cin :
      ∑ j ∈ range (n+1), DeltaEnergy.sq (fun i => r * past w (fun e => u e i) j) ≤
      ∑ j ∈ range n, DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) := by
    unfold DeltaEnergy.sq
    rw [sum_comm, sum_comm (s := range n)]
    exact sum_le_sum fun i _ => incoming w n r (fun e => u e i) hr gap
  have total := sum_le_sum done
  rw [sum_add_distrib, sum_add_distrib] at total
  rw [sum_range_succ] at cin
  rw [sum_range_succ, sum_range_succ]
  linarith only [total, cin, part]

/--
id: F3744
from: [I0555, E03904]
keywords: [clock, mantissa gap, finite history, W9]

The actual mantissa interval satisfies the stronger prefix condition.
-/
theorem gap : (511/257:ℝ)/2+(511/257)*(1/2)^10+(1/2)^10 ≤ 1 := by norm_num

/--
id: F3745
from: [I0555, F2865, E03906]
keywords: [value channels, directional read, query, energy]

Each column is tested against the same contractive direction.
-/
theorem query (M : ℝ) (q : I → ℝ) (z : J → I → ℝ) (budget : J → ℝ)
    (key : DeltaEnergy.sq q ≤ 1) (ok : ∀ j, DeltaEnergy.sq (z j) ≤ budget j) :
    ∑ j, (M*dot q (z j))^2 ≤ M^2*∑ j, budget j := by
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_left ((WindowEnvelope.direction _ _ key).trans (ok j)) (sq_nonneg _)

/--
id: F3746
from: [I0555, E03906]
keywords: [Minkowski inequality, value moment, rounding errors, drive energy]

Use a bound on the unrounded drive and the square root of the site count.
The result allows the two errors to align.
-/
theorem drive (v x : J → ℝ) (g A B : ℝ) (hg : 0 ≤ g) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (size' : ∑ j, (x j)^2 ≤ A^2) (count : (Fintype.card J:ℝ) ≤ B^2)
    (entry : ∀ j, |v j| ≤ g*|x j| + 1/2) :
    ∑ j, (v j)^2 ≤ (g*A+B/2)^2 := by
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun j => |x j|) (fun _ : J => (1:ℝ))
  simp only [mul_one, sq_abs, one_pow, sum_const, card_univ, nsmul_eq_mul] at cs
  have s := mul_le_mul size' count (by positivity) (sq_nonneg A)
  have ab : ∑ j, |x j| ≤ A*B := by
    nlinarith only [cs, s, mul_nonneg ha hb]
  have e : ∑ j, (v j)^2 ≤ ∑ j, (g^2*(x j)^2 + g*|x j| + 1/4) := by
    refine sum_le_sum fun j _ => ?_
    have h := pow_le_pow_left₀ (abs_nonneg _) (entry j) 2
    rw [sq_abs] at h
    nlinarith only [h, congrArg (fun y : ℝ => g^2*y) (sq_abs (x j))]
  rw [sum_add_distrib,sum_add_distrib,← mul_sum,← mul_sum,sum_const,card_univ,nsmul_eq_mul] at e
  linarith only [e, mul_le_mul_of_nonneg_left ab hg,
    mul_le_mul_of_nonneg_left size' (sq_nonneg g), count]

/--
id: F3747
from: [I0555, F2865, E03905]
keywords: [causal envelope, innovation, query, integer lift]

A state budget for one value channel supplies both local numerator caps.
-/
theorem numerators (k x : I → ℝ) (d M : ℝ) (key : DeltaEnergy.sq k ≤ 1)
    (cap : DeltaEnergy.sq x ≤ 4096*(65536+1/2)^2)
    (now : |d| ≤ 65536) (clock : 0 ≤ M ∧ M ≤ 2^25) :
    |M*(d-dot k x)| ≤ 6400000*2^25 := by
  have h := (WindowEnvelope.direction _ _ key).trans cap
  have p : |dot k x| ≤ 64*(65536+1/2) := by
    rw [abs_le]
    constructor <;> nlinarith only [h]
  rw [abs_mul,abs_of_nonneg clock.1]
  have s := (abs_sub _ _).trans (add_le_add now p)
  exact (mul_le_mul clock.2 s (abs_nonneg _) (by norm_num)).trans (by norm_num)

/--
id: F3748
from: [I0555, F3194, E03904]
keywords: [integer energy, effective innovation, field size, causal sequence]

Use a uniform inverse scale on the entire genuine trajectory.
-/
theorem whole (U : J → ℤ) (b v : J → ℝ) (count : Fintype.card J ≤ 4096*128)
    (scale : ∀ j, |(U j:ℝ)| ≤ 32*|b j|) (hi : ∀ j, |v j| ≤ 65536+1/2)
    (spending : ∑ j, (b j)^2 ≤ 4*∑ j, (v j)^2) :
    ∑ j, (U j)^2 ≤ (9223512774880002048:ℤ) := by
  have u : ∑ j, (U j:ℝ)^2 ≤ 32^2*∑ j, (b j)^2 := by
    rw [mul_sum]
    refine sum_le_sum fun j _ => ?_
    simpa only [mul_pow,sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (scale j) 2
  have a : ∑ j, (v j)^2 ≤ ∑ _ : J, (65536+1/2:ℝ)^2 := sum_le_sum fun j _ =>
    by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hi j) 2
  rw [sum_const, card_univ, nsmul_eq_mul] at a
  have c : (Fintype.card J:ℝ) ≤ 4096*128 := by exact_mod_cast count
  have r : ∑ j, (U j:ℝ)^2 ≤ 9223512774880002048 := by linarith only [u,a,c,spending]
  exact_mod_cast r

/--
id: F3749
from: [I0555, F3748, F3323, E03904]
keywords: [moment, energy lift, canonical residue, Akita, subset]

A subset needs no separate envelope once the whole sum fits.
-/
theorem recover (U : J → ℤ) (s : Finset J) (c : F)
    (cap : ∑ j, (U j)^2 ≤ (9223512774880002048:ℤ))
    (eqn : c = ((∑ j ∈ s, (U j)^2 : ℤ) : F)) :
    (c.val:ℤ) = ∑ j ∈ s, (U j)^2 := by
  let e := ∑ j ∈ s, (U j)^2
  have h : 0 ≤ e := sum_nonneg fun _ _ => sq_nonneg _
  have b : e < (P:ℤ) := lt_of_le_of_lt
    ((sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun j _ _ => sq_nonneg (U j))).trans cap)
    (by decide)
  have d : e.toNat < P := by omega
  have w : c = (e.toNat:F) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg h]
    exact eqn
  rw [w,ZMod.val_natCast_of_lt d,Int.toNat_of_nonneg h]

end
end Akita.LiveMoment
