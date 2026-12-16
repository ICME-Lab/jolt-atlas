import Akita.ClockCarry
import Akita.DeltaForgetting

/-! I0416. Transport a rounding correction through a delta write. -/
namespace Akita.CarryAlignment
open DeltaEnergy Finset Readback
noncomputable section
variable {I : Type*} [Fintype I]

def defect (p k : I → ℝ) (b w : ℝ) := scale w k - write p k b 0
def corrected (x y p : I → ℝ) (r : ℝ) := x - y + scale r p

/--
id: F2773
from: [I0416, F2676, F2695, F2771, E02873]
keywords: [error feedback, Gated DeltaNet, rank-one update, transport identity]

The new residue cancels exactly in the corrected error. Only one
key-space defect and the discarded tail join the contracted error. -/
theorem transport (x y p k : I → ℝ) (a b f w r s d : ℝ) :
    corrected (write (scale a x) k b (f+a*w*r-s-d))
      (write (scale a y) k b f) k s =
      write (scale a (corrected x y p r)) k b 0 +
        scale (a*r) (defect p k b w) - scale d k := by
  have lin : dot k (scale a (corrected x y p r)) =
      dot k (scale a x) - dot k (scale a y) + a*r*dot k p := by
    simp only [dot,corrected,scale,Pi.add_apply,Pi.sub_apply,mul_sum,
      ← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  unfold corrected at lin
  funext i
  simp only [Pi.add_apply,Pi.sub_apply,defect,write,lin,scale,corrected]
  ring

/--
id: F2774
from: [I0416, F2673, F2773, E02875]
keywords: [squared error, key correlation, one dimensional objective, quadratic]

Only the squared key length and consecutive dot product affect the
choice. All terms involving the old key norm cancel. -/
theorem compare (p k : I → ℝ) (b d u v : ℝ) :
    DeltaEnergy.sq (defect p k b (d*u)) - DeltaEnergy.sq (defect p k b (d*v)) =
      d*(u-v)*(d*DeltaEnergy.sq k*(u+v)-2*((1-b*DeltaEnergy.sq k)*dot k p)) := by
  have ex (w : ℝ) : DeltaEnergy.sq (defect p k b w) =
      (w+b*dot k p)^2 * DeltaEnergy.sq k -
      2*(w+b*dot k p)*dot k p + DeltaEnergy.sq p := by
    unfold DeltaEnergy.sq defect write scale
    simp only [Pi.sub_apply]
    set t := dot k p
    have pair : 2*(w+b*t)*t = ∑ i, 2*(w+b*t)*(k i*p i) := by
      conv_lhs => rhs;rw [show t=dot k p from rfl];unfold dot
      rw [mul_sum]
    rw [pair,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [ex,ex]
  ring

/--
id: F2775
from: [I0416, F2745, F2774, E02875]
keywords: [clipped nearest integer, sign, saturation, tie breaking]

Adjacent comparisons prove optimality on the entire signed grid, and
strictly exclude every larger coefficient. -/
theorem neighbors (H R : ℝ) (m n cap : ℤ) (pos : 0 < H)
    (lower : -cap ≤ n) (upper : n ≤ cap)
    (lo : m= -cap ∨ H*(2*(m:ℝ)-1) ≤ 2*R)
    (hi : m=cap ∨ 2*R < H*(2*(m:ℝ)+1)) :
    0 ≤ ((n:ℝ)-m)*(H*(n+m)-2*R) ∧
    (m<n → 0 < ((n:ℝ)-m)*(H*(n+m)-2*R)) := by
  rcases lt_trichotomy n m with lt | eq | gt
  · have l := lo.resolve_left (by omega)
    have sub : (n:ℝ)+1 ≤ m := by exact_mod_cast lt
    have limit := mul_le_mul_of_nonneg_left
      (show (n:ℝ)+m ≤ 2*m-1 by linarith) pos.le
    exact ⟨mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith),by omega⟩
  · simp [eq]
  · have h := hi.resolve_left (by omega)
    have sub : (m:ℝ)+1 ≤ n := by exact_mod_cast gt
    have limit := mul_le_mul_of_nonneg_left
      (show 2*(m:ℝ)+1 ≤ n+m by linarith) pos.le
    have e : 0 < ((n:ℝ)-m)*(H*(n+m)-2*R) := mul_pos (by linarith) (by linarith)
    exact ⟨e.le,fun _ => e⟩

/--
id: F2776
from: [I0416, F2774, F2775, E02873, E02875]
keywords: [least squares, shared coefficient, proof-oriented quantization, optimal feedback]

Two scalar comparisons choose a common multiplier minimizing the
key-space defect on the discrete feasible set. -/
theorem optimal (p k : I → ℝ) (b d : ℝ) (m n cap : ℤ)
    (hd : 0 < d) (key : 0 < DeltaEnergy.sq k) (lower : -cap ≤ n) (upper : n ≤ cap)
    (lo : m= -cap ∨ d*DeltaEnergy.sq k*(2*(m:ℝ)-1) ≤ 2*((1-b*DeltaEnergy.sq k)*dot k p))
    (hi : m=cap ∨ 2*((1-b*DeltaEnergy.sq k)*dot k p) < d*DeltaEnergy.sq k*(2*(m:ℝ)+1)) :
    DeltaEnergy.sq (defect p k b (d*m)) ≤ DeltaEnergy.sq (defect p k b (d*n)) ∧
    (m<n → DeltaEnergy.sq (defect p k b (d*m)) < DeltaEnergy.sq (defect p k b (d*n))) := by
  have both := neighbors _ _ m n cap (mul_pos hd key) lower upper lo hi
  rw [← sub_nonneg,compare,mul_assoc]
  refine ⟨mul_nonneg hd.le both.1,fun h => ?_⟩
  rw [← sub_pos,compare,mul_assoc]
  exact mul_pos hd (both.2 h)

/--
id: F2777
from: [I0416, F2776, E02875]
keywords: [integer scale, mantissa, quantized key, clock jump]

Clearing the common positive denominator yields integer sufficient
statistics when the inputs are scaled integers. -/
theorem units (G D J L b z : ℝ) (hj : 0 < J) (hl : 0 < L) :
    (z/L * (G/L)) * (J*L^2) = J*G*z ∧
    ((1-b/J*(G/L))*(D/L))*(J*L^2)=(J*L-b*G)*D := by
  constructor <;> field_simp

/--
id: F2778
from: [I0416, F2773, F2776, E02873]
keywords: [collinear keys, exact cancellation, gate, sign]

A collinear previous key can be transported with zero defect if its
signed contraction is representable. -/
theorem parallel (k : I → ℝ) (b s : ℝ) :
    defect (scale s k) k b (s*(1-b*DeltaEnergy.sq k)) = 0 := by
  have align : dot k (scale s k) = s*DeltaEnergy.sq k := by
    unfold dot scale DeltaEnergy.sq
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  funext i
  simp only [defect,Pi.sub_apply,write,align,scale,Pi.zero_apply]
  ring

/--
id: F2779
from: [I0416, F2765, F2771, E02873]
keywords: [integer carry, modulus, signed midpoint, bounded drive]

Every allowed multiplier keeps the normalized drive strictly inside
the half interval, even at a signed endpoint. -/
theorem bounded (H S D J M : ℝ) (hd : 0 < D) (hj : 0 < J)
    (order : S ≤ J*D) (bound : |2*H| < S) (hm : J*|M| ≤ 16384) :
    |M*(H/16384)/D| < 1/2 := by
  have h : |2*H| < J*D := bound.trans_le order
  rw [abs_mul,abs_of_pos (by norm_num : (0:ℝ)<2)] at h
  rw [abs_div,abs_mul,abs_div,abs_of_pos hd,abs_of_pos (by norm_num : (0:ℝ)<16384)]
  apply (div_lt_div_iff₀ hd (by norm_num)).mpr
  apply lt_of_mul_lt_mul_left _ hj.le
  nlinarith only [mul_lt_mul_of_pos_left h (show (0:ℝ)<16384 by norm_num),
    mul_le_mul_of_nonneg_right hm (abs_nonneg H)]

private theorem scaled (x : I → ℝ) (u r : ℝ) (hx : DeltaEnergy.sq x ≤ r^2) :
    DeltaEnergy.sq (scale u x) ≤ (|u| * r)^2 := by
  rw [mul_pow,sq_abs]
  apply le_trans _ (mul_le_mul_of_nonneg_left hx (sq_nonneg u))
  unfold DeltaEnergy.sq scale
  rw [mul_sum]
  exact le_of_eq (sum_congr rfl fun i _ => by ring)

/--
id: F2780
from: [I0416, F2674, F2694, F2773, F2776, E02875]
keywords: [nonexpansive update, error propagation, rank-one memory, key variation]

The defect is paid in proportion to the preceding residue and to the
actual decay. No inverse gate factor multiplies the discarded tail. -/
theorem step (z k v : I → ℝ) (a b r e R V : ℝ) (hr : 0 ≤ R) (hv : 0 ≤ V)
    (hz : DeltaEnergy.sq z ≤ R^2) (hdef : DeltaEnergy.sq v ≤ V^2)
    (hb : 0 ≤ b) (top : b ≤ 1) (unit : DeltaEnergy.sq k ≤ 1) :
    DeltaEnergy.sq (write (scale a z) k b 0 + scale (a*r) v - scale e k) ≤
      (|a| * R + |a*r| * V + |e|)^2 := by
  have first : DeltaEnergy.sq (write (scale a z) k b 0) ≤ (|a| * R)^2 := by
    have hp := budget (scale a z) k b 0 0 hb
      ((mul_le_of_le_one_right hb unit).trans top) le_rfl (by simp)
    rw [add_zero] at hp
    exact hp.trans (scaled z a R hz)
  have second := scaled v (-(a*r)) V hdef
  rw [abs_neg] at second
  have both := DeltaForgetting.triangle _ _ _ _ (mul_nonneg (abs_nonneg _) hr)
    (mul_nonneg (abs_nonneg _) hv) first second
  have eq : write (scale a z) k b 0 - scale (-(a*r)) v =
      write (scale a z) k b 0 + scale (a*r) v := by
    funext i
    simp only [Pi.sub_apply,Pi.add_apply,scale]
    ring
  rw [eq] at both
  have last : DeltaEnergy.sq (scale e k) ≤ |e|^2 := by
    simpa only [mul_one] using scaled k e 1 (by simpa using unit)
  exact DeltaForgetting.triangle _ _ _ _ (by positivity) (abs_nonneg e) both last

/--
id: F2781
from: [I0416, F2773, F2780, E02873, E02875]
keywords: [trajectory, fixed data, transported remainder, deterministic error, Gated DeltaNet]

For a fixed input sequence and clock the corrected error has an
explicit computable scalar allowance, also for changing keys. -/
theorem path (x y p : ℕ → I → ℝ) (a b f w r d R V : ℕ → ℝ) (T : ℕ)
    (start : x 0 = y 0) (init : r 0=0)
    (pos : ∀ i ≤ T, 0 ≤ R i)
    (data : ∀ i < T, 0 ≤ b i ∧ b i ≤ 1 ∧ DeltaEnergy.sq (p (i+1)) ≤ 1 ∧
      0 ≤ V i ∧ DeltaEnergy.sq (defect (p i) (p (i+1)) (b i) (w i)) ≤ (V i)^2 ∧
      x (i+1) = write (scale (a i) (x i)) (p (i+1)) (b i)
        (f i+a i*w i*r i-r (i+1)-d i) ∧
      y (i+1) = write (scale (a i) (y i)) (p (i+1)) (b i) (f i) ∧
      |a i| * R i + |a i*r i| * V i + |d i| ≤ R (i+1)) :
    DeltaEnergy.sq (corrected (x T) (y T) (p T) (r T)) ≤ (R T)^2 := by
  induction T with
  | zero => simp [start,init,corrected,scale,DeltaEnergy.sq,sq_nonneg]
  | succ t ih =>
    obtain ⟨gate,top,key,pv,defectBound,hx,hy,fee⟩ := data t (by omega)
    have prior := ih (fun i h => pos i (by omega)) (fun i h => data i (by omega))
    rw [hx,hy,transport]
    apply (step _ _ _ _ _ _ _ _ _ (pos t (by omega)) pv prior defectBound gate top key).trans
    have := pos t (by omega)
    exact pow_le_pow_left₀ (by positivity) fee _

/--
id: F2782
from: [I0416, F2694, F2781, E02875]
keywords: [uncorrected state, final error, query read, rounding allowance]

Recover the ordinary state error by paying for the final carry once. -/
theorem recover (x y p : I → ℝ) (r R : ℝ) (pos : 0 ≤ R)
    (key : DeltaEnergy.sq p ≤ 1) (h : DeltaEnergy.sq (corrected x y p r) ≤ R^2) :
    DeltaEnergy.sq (x-y) ≤ (R+|r|)^2 := by
  have last : DeltaEnergy.sq (scale r p) ≤ |r|^2 := by
    simpa only [mul_one] using scaled p r 1 (by simpa using key)
  simpa only [corrected,add_sub_cancel_right] using
    DeltaForgetting.triangle _ _ _ _ pos (abs_nonneg r) h last

end
end Akita.CarryAlignment
