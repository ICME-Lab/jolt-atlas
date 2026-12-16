import Akita.DeltaClock

/-! I0400. Lift a quotient from the 64-bit field using earlier writes only.
The real input x abbreviates the exact rational numerator divided by D. -/
namespace Akita.DeltaLift
open Finset Readback DeltaEnergy
noncomputable section

def nearest (x : ℝ) (u : ℤ) := -(1/2:ℝ) ≤ x-u ∧ x-u < 1/2

def checked (x : ℝ) (u : ℤ) :=
  |(u:ℝ)| ≤ 8388608 ∧ ∃ (D e : ℝ) (z : ℤ), 0 < D ∧ D ≤ 2^40 ∧
    -D ≤ 2*e ∧ 2*e < D ∧ D*(x-u)-e = (2^64-59)*z

/--
id: F2687
from: [I0400, F1744, F1747, E02789]
keywords: [modular lifting, nearest quotient, centered remainder, Akita, width]

A bound on the rational input and an independent cap on the
supplied quotient suffice even for negative ties. -/
theorem lift (x : ℝ) (u : ℤ) (h : checked x u) (bound : |x| ≤ 6400000) :
    nearest x u := by
  obtain ⟨hu,D,e,z,hD,hM,lo,hi,eq⟩ := h
  have small : |D*(x-u)-e| < 2^64-59 := by
    apply (abs_sub _ _).trans_lt
    rw [abs_mul,abs_of_pos hD]
    have d : |x-u| ≤ 6400000 + 8388608 := (abs_sub ..).trans (add_le_add bound hu)
    have he : |e| ≤ 2^40/2 := abs_le.mpr ⟨by linarith,by linarith⟩
    linarith only [add_le_add (mul_le_mul hM d (abs_nonneg _) (by positivity)) he]
  have hz : z = 0 := by
    by_contra ne
    have one : (1:ℝ) ≤ |(z:ℝ)| := by exact_mod_cast Int.one_le_abs ne
    rw [eq,abs_mul,abs_of_pos (by norm_num : (0:ℝ) < 2^64-59)] at small
    linarith only [one,small]
  rw [hz,Int.cast_zero,mul_zero] at eq
  exact ⟨(mul_le_mul_iff_right₀ hD).mp (by linarith only [eq,lo]),
    (mul_lt_mul_iff_right₀ hD).mp (by linarith only [eq,hi])⟩

/--
id: F2688
from: [I0400, F2687, E02789]
keywords: [honest quotient, range completeness, gate, saturation]

Correct rounding fits the cap. At input zero a nonzero
integer cannot be admitted by the rounding rule. -/
theorem honest (x : ℝ) (u : ℤ) (bound : |x| ≤ 6400000) (h : nearest x u) :
    |(u:ℝ)| ≤ 8388608 ∧ (x=0 → u=0) := by
  obtain ⟨lo,hi⟩ := h
  obtain ⟨a,b⟩ := abs_le.mp bound
  refine ⟨abs_le.mpr ⟨by linarith,by linarith⟩,fun zero => ?_⟩
  by_contra ne
  have one : (1:ℝ) ≤ |(u:ℝ)| := by exact_mod_cast Int.one_le_abs ne
  have small : |(u:ℝ)| < 1 := abs_lt.mpr ⟨by linarith,by linarith⟩
  exact (not_lt.mpr one) small

variable {I : Type*} [Fintype I]

/--
id: F2689
from: [I0400, F1114, F2674, F2685, E02789]
keywords: [unwindowed energy, normalized query, Cauchy-Schwarz, stale state]

A directional read costs the square root of the prefix budget
multiplied by the actual attenuation bound. -/
theorem direction (x k : I → ℝ) (a c : ℝ) (t : ℕ) (ht : t ≤ 1048576)
    (hx : DeltaEnergy.sq x ≤ t*5760^2) (hk : DeltaEnergy.sq k ≤ 1) (ha : |a| ≤ c) :
    |dot k (scale a x)| ≤ c*6291456 := by
  have read : dot k (scale a x) = a*dot k x := by
    unfold dot scale
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have t' : (t:ℝ) ≤ 1048576 := by exact_mod_cast ht
  have hh : (dot k x)^2 ≤ DeltaEnergy.sq k * DeltaEnergy.sq x := sum_mul_sq_le_sq_mul_sq univ k x
  have cap : DeltaEnergy.sq k * DeltaEnergy.sq x ≤ DeltaEnergy.sq x :=
    mul_le_of_le_one_left (sum_nonneg fun _ _ => sq_nonneg _) hk
  have d : |dot k x| ≤ 6291456 := by
    nlinarith only [hh,cap,hx,t',sq_abs (dot k x)]
  rw [read,abs_mul]
  exact mul_le_mul ha d (abs_nonneg _) ((abs_nonneg _).trans ha)

/--
id: F2690
from: [I0400, F2674, F2687, F2688, E02789]
keywords: [rounded drive, zero gate, stale feedback, energy cost]

The actual write on the untruncated prefix has drive u+b*m
when u is the accepted integer update. The dropped read is r. -/
theorem fee (b v m r : ℝ) (u : ℤ) (gate : b=0 ∨ 1/256 ≤ b)
    (top : b ≤ 1) (val : |v| ≤ 4096) (past : |r| ≤ 1536)
    (h : nearest (b*(v-(m-r))) u) : (u+b*m)^2 ≤ b*5760^2 := by
  rcases gate with zero | pos
  · subst b
    have z := (honest _ _ (by simp) h).2 (by simp)
    simp [z]
  have non : 0 ≤ b := by linarith
  have cost : |(u:ℝ)+b*m| ≤ b*5760 := by
    obtain ⟨lo,hi⟩ := h
    obtain ⟨a,d⟩ := abs_le.mp val
    obtain ⟨e,f⟩ := abs_le.mp past
    apply abs_le.mpr
    constructor <;> nlinarith
  calc
    _ ≤ (b*5760)^2 := by rw [← sq_abs]; gcongr
    _ = b^2*5760^2 := mul_pow _ _ _
    _ ≤ _ := by gcongr; nlinarith

def predict (x y k : I → ℝ) (a c : ℝ) :=
  dot k (scale a x) - dot k (scale c y)

/--
id: F2691
from: [I0400, F2674, F2687, F2689, F2690, E02789]
keywords: [first invalid update, modular discrepancy, induction, Gated DeltaNet]

Once every earlier prefix has its budget, a modular check forces
this exact update and preserves the next prefix budget. -/
theorem advance (x y k : I → ℝ) (a c b v : ℝ) (u : ℤ) (l t : ℕ)
    (hl : l ≤ t) (ht : t < 1048576)
    (old : DeltaEnergy.sq x ≤ t*5760^2) (stale : DeltaEnergy.sq y ≤ l*5760^2) (hk : DeltaEnergy.sq k ≤ 1)
    (ha : |a| ≤ 1) (hc : |c| ≤ 1/4096) (hb : b=0 ∨ 1/256 ≤ b)
    (top : b ≤ 1) (val : |v| ≤ 4096)
    (h : checked (b*(v-predict x y k a c)) u) :
    nearest (b*(v-predict x y k a c)) u ∧
    DeltaEnergy.sq (fun i => a*x i+k i*u) ≤ (t+1:ℝ)*5760^2 := by
  have non : 0 ≤ b := by rcases hb with rfl | h' <;> linarith
  have big := direction x k a 1 t ht.le old hk ha
  have small : |dot k (scale c y)| ≤ 1536 := by
    simpa only [show (1/4096:ℝ)*6291456 = 1536 by norm_num] using
      direction y k c (1/4096) l (hl.trans ht.le) stale hk hc
  have bound : |b*(v-predict x y k a c)| ≤ 6400000 := by
    rw [abs_mul,abs_of_nonneg non]
    apply (mul_le_of_le_one_left (abs_nonneg _) top).trans
    apply (abs_sub _ _).trans
    unfold predict
    linarith only [val,big,small,abs_sub (dot k (scale a x)) (dot k (scale c y))]
  have hon := lift _ _ h bound
  refine ⟨hon,?_⟩
  have hfee := fee b v (dot k (scale a x)) (dot k (scale c y)) u hb top val small hon
  have save := budget (scale a x) k b (u+b*dot k (scale a x)) (5760^2) non
    ((mul_le_of_le_one_right non hk).trans top) (by norm_num) hfee
  have shrink : DeltaEnergy.sq (scale a x) ≤ DeltaEnergy.sq x := by
    apply sum_le_sum
    intro i _
    unfold scale
    rw [mul_pow]
    exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [abs_le.mp ha])
  have drop : write (scale a x) k b (u+b*dot k (scale a x)) = fun i => a*x i+k i*u := by
    funext i
    simp only [write,add_sub_cancel_right,scale]
  rw [drop] at save
  linarith only [old,shrink,save]

/--
id: F2692
from: [I0400, F2687, F2689, F2691, E02789]
keywords: [output lift, post-write state, query projection, centered division]

The post-write read lifts with the very same omitted prefix. -/
theorem query (x y q : I → ℝ) (c : ℝ) (z : ℤ) (l t : ℕ)
    (hl : l ≤ t) (ht : t ≤ 1048576)
    (post : DeltaEnergy.sq x ≤ t*5760^2) (stale : DeltaEnergy.sq y ≤ l*5760^2)
    (hq : DeltaEnergy.sq q ≤ 1) (hc : |c| ≤ 1/4096) (h : checked (predict x y q 1 c) z) :
    nearest (predict x y q 1 c) z := by
  have big := direction x q 1 1 t ht post hq (by norm_num)
  have small := direction y q c (1/4096) l (hl.trans ht) stale hq hc
  apply lift _ _ h
  unfold predict
  apply (abs_sub ..).trans
  linarith only [big,small]

/--
id: F2693
from: [I0400, F2685, F2686, F2691, F2692, E02789]
keywords: [causal lift, strong induction, sliding window, modular soundness, Gated DeltaNet]

All rounded updates and queries lift in temporal order, using
mathematical prefixes defined even for a hostile candidate. -/
theorem causal (T : ℕ) (x k q : ℕ → I → ℝ) (a c b v : ℕ → ℝ) (l : ℕ → ℕ)
    (u z : ℕ → ℤ) (cap : T ≤ 1048576) (start : x 0 = 0)
    (step : ∀ t < T, l t ≤ t ∧ |a t| ≤ 1 ∧ |c t| ≤ 1/4096 ∧
      (b t=0 ∨ 1/256 ≤ b t) ∧ b t ≤ 1 ∧ |v t| ≤ 4096 ∧
      DeltaEnergy.sq (k t) ≤ 1 ∧ DeltaEnergy.sq (q t) ≤ 1 ∧
      x (t+1) = (fun i => a t*x t i+k t i*u t) ∧
      checked (b t*(v t-predict (x t) (x (l t)) (k t) (a t) (c t))) (u t) ∧
      checked (predict (x (t+1)) (x (l t)) (q t) 1 (c t)) (z t)) :
    (∀ t ≤ T, DeltaEnergy.sq (x t) ≤ t*5760^2) ∧
    ∀ t < T, nearest (b t*(v t-predict (x t) (x (l t)) (k t) (a t) (c t))) (u t) ∧
      nearest (predict (x (t+1)) (x (l t)) (q t) 1 (c t)) (z t) := by
  have energy (n : ℕ) (hn : n ≤ T) : DeltaEnergy.sq (x n) ≤ n*5760^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero => simp [start,DeltaEnergy.sq]
      | succ t =>
        obtain ⟨hl,ha,hc,hb,top,hv,hk,_,eq,check,_⟩ := step t hn
        rw [eq,Nat.cast_succ]
        exact (advance _ _ _ _ _ _ _ _ _ _ hl (by omega)
          (ih t (by omega) (by omega)) (ih (l t) (by omega) (by omega))
          hk ha hc hb top hv check).2
  refine ⟨energy,fun t ht => ?_⟩
  obtain ⟨hl,ha,hc,hb,top,hv,hk,hq,_,check,out⟩ := step t ht
  have old := energy (l t) (by omega)
  exact ⟨(advance _ _ _ _ _ _ _ _ _ _ hl (by omega) (energy t ht.le)
    old hk ha hc hb top hv check).1,
    query _ _ _ _ _ _ _ (by omega) (by omega) (energy (t+1) ht) old hq hc out⟩

end
end Akita.DeltaLift
