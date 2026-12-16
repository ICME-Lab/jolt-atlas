import Akita.WindowEnvelope

/-! I0430. Transport two rank-one recurrences to the same endpoint.
The drives can differ through any of the scalar gates and clocks. -/
namespace Akita.RetentionEnergy
open Readback DeltaEnergy Finset
noncomputable section
variable {I : Type*} [Fintype I]

def err (x y : I → ℝ) (r s : ℝ) := scale r x - scale s y

def difference (x y k : I → ℝ) (b c m v u : ℝ) :=
  m*(v-u) + (b-m)*(v-dot k x) - (c-m)*(u-dot k y)

/--
id: F2932
from: [I0430, F2673]
keywords: [rank-one write, energy identity, gate, lossless square]

After completing the square, the drive budget has an additional
factor 2 minus the gate times the squared norm of the key. -/
theorem square (x k : I → ℝ) (b f : ℝ) :
    b*(2-b*DeltaEnergy.sq k)*(DeltaEnergy.sq (write x k b f)-DeltaEnergy.sq x) +
    ((2-b*DeltaEnergy.sq k)*(f-b*dot k x)-f)^2 = f^2 := by
  linear_combination -(2-b*DeltaEnergy.sq k) * balance x k b f

/--
id: F2933
from: [I0430, F2674, F2932]
keywords: [sharpened allowance, projection energy, zero gate, feedback]

A nonnegative allowance with the sharper drive factor suffices even
when the comparison gate vanishes. -/
theorem charge (x k : I → ℝ) (b f z : ℝ) (gate : 0 ≤ b)
    (key : b*DeltaEnergy.sq k < 2) (cost : 0 ≤ z)
    (fee : f^2 ≤ b*(2-b*DeltaEnergy.sq k)*z) :
    DeltaEnergy.sq (write x k b f) ≤ DeltaEnergy.sq x + z := by
  rcases gate.eq_or_lt with h | h
  · exact budget _ _ _ _ _ gate (by simp [← h]) cost (by simpa [← h] using fee)
  apply sub_le_iff_le_add'.mp
  apply (mul_le_mul_iff_right₀ (mul_pos h (sub_pos.mpr key))).mp
  exact (le_add_of_nonneg_right (sq_nonneg _)).trans ((square x k b f).le.trans fee)

/--
id: F2934
from: [I0430, F2676]
keywords: [terminal retention, normalized drive, zero decay, rank-one write]

Scale the state and target of each local write by the remaining
retention. This uses no inverse retention. -/
theorem transport (x k : I → ℝ) (a b r t v : ℝ) (sync : t*a=r) :
    scale t (write (scale a x) k b (b*v)) = write (scale r x) k b (b*(t*v)) := by
  have proj : t * dot k (scale a x) = dot k (scale r x) := by
    simp only [dot,scale,mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [← sync]
    ring
  funext i
  simp only [scale,write]
  linear_combination (x i) * sync - (k i*b)*proj

/--
id: F2935
from: [I0430, F2676, F2695]
keywords: [gate mismatch, innovation, difference trajectory, comparison coefficient]

The difference between writes with any two gates is again a write
using an arbitrary comparison gate and two innovation residuals. -/
theorem correction (x y k : I → ℝ) (b c m v u : ℝ) :
    write x k b (b*v) - write y k c (c*u) =
    write (x-y) k m (difference x y k b c m v u) := by
  have proj : dot k (x-y) = dot k x - dot k y := by
    simp only [dot,Pi.sub_apply,mul_sub,sum_sub_distrib]
  funext i
  simp only [write,Pi.sub_apply,difference,proj]
  ring

/--
id: F2936
from: [I0430, F2675, F2933, F2934, F2935]
keywords: [Gated DeltaNet, paired endpoint, decay products, error propagation, gate rounding]

Transport both histories independently. Each charge controls a
difference of terminal contributions with the same key. -/
theorem cumulative (x y k : ℕ → I → ℝ) (a d b c v u r s m z : ℕ → ℝ) (T : ℕ)
    (steps : ∀ i < T,
      x (i+1) = write (scale (a i) (x i)) (k i) (b i) (b i*v i) ∧
      y (i+1) = write (scale (d i) (y i)) (k i) (c i) (c i*u i) ∧
      r (i+1)*a i = r i ∧ s (i+1)*d i = s i ∧
      0 ≤ m i ∧ m i*DeltaEnergy.sq (k i) < 2 ∧ 0 ≤ z i ∧
      (difference (scale (r i) (x i)) (scale (s i) (y i)) (k i)
        (b i) (c i) (m i) (r (i+1)*v i) (s (i+1)*u i))^2 ≤
       m i*(2-m i*DeltaEnergy.sq (k i))*z i) :
    DeltaEnergy.sq (err (x T) (y T) (r T) (s T)) ≤
      DeltaEnergy.sq (err (x 0) (y 0) (r 0) (s 0)) + ∑ i ∈ range T, z i := by
  induction T with
  | zero => simp
  | succ t ih =>
    obtain ⟨hx,hy,hr,hs,hm,hk,hz,hf⟩ := steps t (by omega)
    have old := ih (fun i hi => steps i (by omega))
    unfold err at old ⊢
    rw [hx,hy,transport _ _ _ _ _ _ _ hr,transport _ _ _ _ _ _ _ hs,
        correction _ _ _ _ _ (m t),sum_range_succ,← add_assoc]
    exact (charge _ _ _ _ _ hm hk hz hf).trans (add_le_add_left old _)

/--
id: F2937
from: [I0430, F2790, F2936]
keywords: [clock error, surviving weights, gate mass, terminal state, quantization]

For common gates only the differences of transported targets remain.
The inputs may already include distinct realized rounding errors. -/
theorem matched (x y k : ℕ → I → ℝ) (a d b v u r s : ℕ → ℝ) (T : ℕ)
    (x0 : x 0=0) (y0 : y 0=0) (rt : r T=1) (st : s T=1)
    (steps : ∀ i < T,
      x (i+1) = write (scale (a i) (x i)) (k i) (b i) (b i*v i) ∧
      y (i+1) = write (scale (d i) (y i)) (k i) (b i) (b i*u i) ∧
      r (i+1)*a i = r i ∧ s (i+1)*d i = s i ∧
      0 ≤ b i ∧ b i*DeltaEnergy.sq (k i) < 2) :
    DeltaEnergy.sq (x T-y T) ≤ ∑ i ∈ range T,
      b i*(r (i+1)*v i-s (i+1)*u i)^2/(2-b i*DeltaEnergy.sq (k i)) := by
  let z (i : ℕ) := b i*(r (i+1)*v i-s (i+1)*u i)^2/(2-b i*DeltaEnergy.sq (k i))
  have bound := cumulative x y k a d b b v u r s b z T (by
    intro i hi
    obtain ⟨hx,hy,hr,hs,hb,hk⟩ := steps i hi
    have den := sub_pos.mpr hk
    refine ⟨hx,hy,hr,hs,hb,hk,div_nonneg (mul_nonneg hb (sq_nonneg _)) den.le,?_⟩
    simp only [difference,sub_self,zero_mul,add_zero,sub_zero,z]
    apply le_of_eq
    field_simp)
  have one (q : I → ℝ) : scale 1 q=q := by funext i; simp [scale]
  have zero (c : ℝ) : scale c (0 : I → ℝ)=0 := by funext i; simp [scale]
  have init : DeltaEnergy.sq (0 : I → ℝ)=0 := by simp [DeltaEnergy.sq]
  simpa only [err,x0,y0,rt,st,one,zero,sub_zero,init,zero_add] using bound

/--
id: F2938
from: [I0430, F2694, F2865, F2937]
keywords: [expiration, endpoint read, query direction, rounding allowance]

A separate matched expiration allowance, full-history allowance and
scalar read error add at the final output. -/
theorem read (x y t q : I → ℝ) (A B R v : ℝ) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (window : DeltaEnergy.sq (x-y) ≤ A^2) (full : DeltaEnergy.sq (y-t) ≤ B^2)
    (key : DeltaEnergy.sq q ≤ 1) (rnd : |v-dot q x| ≤ R) :
    |v-dot q t| ≤ R+(A+B) := by
  have both := DeltaForgetting.triangle (x-y) (t-y) A B ha hb window (by
    rw [show t-y=-(y-t) by abel]
    simpa only [DeltaEnergy.sq,Pi.neg_apply,neg_sq] using full)
  rw [sub_sub_sub_cancel_right] at both
  have h := (WindowEnvelope.direction q (x-t) key).trans both
  have eq : dot q (x-t) = dot q x-dot q t := by
    simp only [dot,Pi.sub_apply,mul_sub,sum_sub_distrib]
  rw [eq] at h
  have bd : |dot q x-dot q t| ≤ A+B := by
    nlinarith only [h, sq_abs (dot q x-dot q t),abs_nonneg (dot q x-dot q t),ha,hb]
  exact (abs_sub_le _ (dot q x) _).trans (add_le_add rnd bd)

/--
id: F2939
from: [I0430, F2694, F2696, F2864]
keywords: [full prefix, omitted history, norm envelope, finite maximum]

The matched reference, live discrepancy and omitted prefix bound
the full normalized prefix of the supplied writes. -/
theorem recover (x r y : I → ℝ) (A G : ℝ) (ha : 0 ≤ A) (hg : 0 ≤ G)
    (live : DeltaEnergy.sq (x-r-y) ≤ (3*A)^2) (cut : DeltaEnergy.sq r ≤ A^2)
    (ref : DeltaEnergy.sq y ≤ G^2) :
    DeltaEnergy.sq x ≤ (G+4*A)^2 := by
  have first := DeltaForgetting.triangle (x-r-y) (-y) (3*A) G (by positivity) hg live
    (by simpa only [DeltaEnergy.sq,Pi.neg_apply,neg_sq] using ref)
  rw [show x-r-y-(-y)=x-r by abel] at first
  have second := DeltaForgetting.triangle (x-r) (-r) (3*A+G) A (by positivity) ha first
    (by simpa only [DeltaEnergy.sq,Pi.neg_apply,neg_sq] using cut)
  rw [show x-r-(-r)=x by abel, show 3*A+G+A=G+4*A by ring] at second
  exact second

/--
id: F2940
from: [I0430, F2697, F2871, F2939]
keywords: [finite maximum, window error, matched trajectory, expiration price]

At a prefix attaining the maximum M, absorb the omitted and live
errors into a multiple of the matched reference bound G. -/
theorem absorb (x r y : I → ℝ) (M G p : ℝ) (hm : 0 ≤ M) (hg : 0 ≤ G)
    (hp : 4 < p) (peak : M^2 = DeltaEnergy.sq x)
    (live : DeltaEnergy.sq (x-r-y) ≤ (3*(M/p))^2)
    (cut : DeltaEnergy.sq r ≤ (M/p)^2) (ref : DeltaEnergy.sq y ≤ G^2) :
    M*(p-4) ≤ G*p := by
  have pos : 0 < p := by linarith
  have bd := recover x r y (M/p) G (by positivity) hg live cut ref
  rw [← peak] at bd
  have h : M ≤ G+4*(M/p) := by
    nlinarith only [bd,hm,show 0 ≤ G+4*(M/p) by positivity]
  have hi := mul_le_mul_of_nonneg_right h pos.le
  rw [add_mul,mul_assoc,div_mul_cancel₀ _ pos.ne'] at hi
  linarith only [hi]

/--
id: F2941
from: [I0430, F2697, F2940]
keywords: [endpoint phase, expiration, clock mantissa, finite error]

The final mantissa ratio c may reduce the normalized live allowance. -/
theorem endpoint (x r y : I → ℝ) (M G p c : ℝ) (hm : 0 ≤ M)
    (hp : 4 < p) (hc : 0 < c) (absorbM : M*(p-4) ≤ G*p)
    (live : DeltaEnergy.sq (x-r-y) ≤ (3*M/(c*p))^2) :
    DeltaEnergy.sq (x-r-y) ≤ (3*G/(c*(p-4)))^2 := by
  have pos : 0 < p := by linarith
  have sub := sub_pos.mpr hp
  apply live.trans
  apply pow_le_pow_left₀ (by positivity)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linear_combination 3*c * absorbM

end
end Akita.RetentionEnergy
