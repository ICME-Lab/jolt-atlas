import Akita.DeltaLift
import Akita.SharedDivisor

/-! I0415. Feed two already checked high pieces of a clock remainder
into the next scalar update. Keep the original prefix budget. -/
namespace Akita.ClockCarry
open SharedDivisor DeltaLift DeltaEnergy Finset Readback

/--
id: F2762
from: [I0415, F1737, F2687, E02868]
keywords: [Gated DeltaNet, shared table, remainder, two limbs, mixed radix]

A single signed high table and two unsigned digits cover the centered
interval exactly. Use B equal to 32768 for updates and 2048 for queries. -/
theorem digits (B s E : ℤ) (hb : 0 < B) :
    (∃ h a, (-8*s ≤ h ∧ h < 8*s) ∧ low B a ∧ low B (E-B*B*h-B*a)) ↔
      -(16*B*B*s) ≤ 2*E ∧ 2*E < 16*B*B*s := by
  have pos := mul_pos hb hb
  have inner (h : ℤ) : (∃ a, low B a ∧ low B (E-B*B*h-B*a)) ↔ low (B*B) (E-B*B*h) := by
    have eq := SharedDivisor.digit B 0 B (E-B*B*h) hb
    rw [mul_zero] at eq
    exact eq
  have conv : (∃ h a, (-8*s ≤ h ∧ h < 8*s) ∧ low B a ∧ low B (E-B*B*h-B*a)) ↔
      (∃ h, (-8*s ≤ h ∧ h < 8*s) ∧ low (B*B) (E-B*B*h)) := by
    constructor
    · rintro ⟨h,a,hh,ha,r⟩
      exact ⟨h,hh,(inner h).mp ⟨a,ha,r⟩⟩
    · rintro ⟨h,hh,r⟩
      obtain ⟨a,ha,b⟩ := (inner h).mpr r
      exact ⟨h,a,hh,ha,b⟩
  rw [conv,digit (B*B) (-8*s) (8*s) E pos]
  constructor <;> rintro ⟨lo,hi⟩ <;> constructor <;> nlinarith only [lo,hi]

/--
id: F2763
from: [I0415, F2762, E02868]
keywords: [typed dictionary, signed word, shared mantissa, table size]

The common high table over all 33 mantissas leaves room for both
low tables in one padded 16-bit domain. -/
theorem size :
    (∑ i ∈ range 33, 16*(32+i)) = 25344 ∧
    25344+32768+2048 = 60160 ∧ 60160 < 65536 ∧
    16*32768*32768 = 2^34 ∧ 16*2048*2048 = 2^26 := by decide

/--
id: F2764
from: [I0415, F2762, E02869]
keywords: [error feedback, carry, centered remainder, exponent jump, exact shift]

The two high digits determine H and every retained shift is integral.
A zero residual has zero carry. -/
theorem pieces (s h a E : ℤ) (j : ℕ) (hj : j ≤ 12)
    (hh : -8*s ≤ h ∧ h < 8*s) (ha : low 32768 a)
    (hr : low 32768 (E-32768*32768*h-32768*a)) :
    let H := 32768*32768*h+32768*a;
    -(2^34*s) ≤ 2*H ∧ 2*H < 2^34*s ∧ 0 ≤ E-H ∧ E-H < 32768 ∧
      (2:ℤ)^j ∣ H ∧ (E=0 → H=0) := by
  dsimp
  unfold SharedDivisor.low at *
  have mul : (2:ℤ)^j ∣ 32768 := by
    rw [show (32768:ℤ)=2^15 by decide]
    exact pow_dvd_pow _ (by omega)
  refine ⟨by omega,by omega,by omega,by omega,?_,?_⟩
  · rw [show 1073741824*h+32768*a=32768*(32768*h+a) by ring]
    exact dvd_mul_of_dvd_left mul _
  · intro he
    have : 32768*h+a=0 := by omega
    omega

/--
id: F2765
from: [I0415, F2684, F2764, E02869]
keywords: [clock ratio, no added scale, causal feedback, Gated DeltaNet]

The real normalized contribution is a decayed previous error. In
particular the negative half tie is allowed and the positive one is not. -/
theorem propagate (H S D J : ℝ) (hs : 0 < S) (hd : 0 < D) (hj : 0 < J)
    (order : S ≤ J*D) (bound : -S ≤ 2*H ∧ 2*H < S) :
    H/J/D = S/(J*D)*(H/S) ∧ -(1/2:ℝ) ≤ H/J/D ∧ H/J/D < 1/2 := by
  refine ⟨by field_simp,?_⟩
  rw [div_div]
  constructor
  · apply (le_div_iff₀ (mul_pos hj hd)).mpr
    linarith
  · apply (div_lt_iff₀ (mul_pos hj hd)).mpr
    linarith

/--
id: F2766
from: [I0415, F2764, E02869]
keywords: [floor carry, discarded tail, normalized error, deterministic rounding]

One normalized tail is strictly below 2 to the minus 24. -/
theorem tail (s E H : ℝ) (hs : 32 ≤ s) (hr : 0 ≤ E-H ∧ E-H < 32768) :
    0 ≤ (E-H)/(2^34*s) ∧ (E-H)/(2^34*s) < 1/2^24 := by
  have h : 0 < 2^34*s := by positivity
  exact ⟨div_nonneg hr.1 h.le,(div_lt_div_iff₀ h (by norm_num)).mpr (by linarith)⟩

/--
id: F2767
from: [I0415, F2674, F2690, F2765, E02870]
keywords: [weak gate, centered carry, dead zone, recurrent energy budget]

Charging the square before dividing by the gate retains the original
budget in the presence of an extra half unit. -/
theorem charge (b v m r w : ℝ) (u : ℤ) (gate : b=0 ∨ 1/256 ≤ b)
    (top : b ≤ 1) (val : |v| ≤ 4096) (past : |r| ≤ 1536)
    (carry : -(1/2:ℝ) ≤ w ∧ w < 1/2)
    (h : nearest (b*(v-(m-r))+w) u) :
    (b=0 → u=0) ∧ (u+b*m)^2 ≤ b*5760^2 := by
  obtain ⟨lo,hi⟩ := h
  rcases gate with zero | pos
  · subst b
    have a : (-1:ℝ) < u := by linarith
    have c : (u:ℝ) < 1 := by linarith
    have a' : -1 < u := by exact_mod_cast a
    have c' : u < 1 := by exact_mod_cast c
    have z : u=0 := by omega
    simp [z]
  have non : 0 ≤ b := by linarith
  have bound : |(u:ℝ)+b*m| ≤ 5632*b+1 := by
    obtain ⟨a,d⟩ := abs_le.mp val
    obtain ⟨e,f⟩ := abs_le.mp past
    apply abs_le.mpr
    constructor <;> nlinarith
  refine ⟨by intro eq;linarith,?_⟩
  calc
    _ ≤ (5632*b+1)^2 := by rw [← sq_abs];gcongr
    _ ≤ _ := by nlinarith [mul_nonneg non (sub_nonneg.mpr top)]

variable {I : Type*} [Fintype I]

/--
id: F2768
from: [I0415, F2674, F2687, F2689, F2691, F2767, E02870]
keywords: [modular lift, Gated DeltaNet, induced error, causal induction]

At the first possibly false update, checked digits of a predecessor
suffice for the same modular lift and energy growth bound. -/
theorem advance (x y k : I → ℝ) (a c b v w : ℝ) (u : ℤ) (l t : ℕ)
    (hl : l ≤ t) (ht : t < 1048576)
    (old : DeltaEnergy.sq x ≤ t*5760^2) (stale : DeltaEnergy.sq y ≤ l*5760^2)
    (hk : DeltaEnergy.sq k ≤ 1) (ha : |a| ≤ 1) (hc : |c| ≤ 1/4096)
    (hb : b=0 ∨ 1/256 ≤ b) (top : b ≤ 1) (val : |v| ≤ 4096)
    (carry : -(1/2:ℝ) ≤ w ∧ w < 1/2) (h : checked (b*(v-predict x y k a c)+w) u) :
    nearest (b*(v-predict x y k a c)+w) u ∧
    DeltaEnergy.sq (fun i => a*x i+k i*u) ≤ (t+1:ℝ)*5760^2 := by
  have non : 0 ≤ b := by rcases hb with rfl | h' <;> linarith
  have big := direction x k a 1 t ht.le old hk ha
  have small : |dot k (scale c y)| ≤ 1536 := by
    simpa only [show (1/4096:ℝ)*6291456 = 1536 by norm_num] using
      direction y k c (1/4096) l (hl.trans ht.le) stale hk hc
  have bound : |b*(v-predict x y k a c)+w| ≤ 6400000 := by
    have lim := mul_le_of_le_one_left (abs_nonneg (v-predict x y k a c)) top
    have half : |w| ≤ 1/2 := abs_le.mpr ⟨carry.1,carry.2.le⟩
    apply (abs_add_le _ _).trans
    rw [abs_mul, abs_of_nonneg non]
    apply (add_le_add lim half).trans
    apply (add_le_add_left (abs_sub v _) _).trans
    unfold predict
    linarith only [val,big,small,abs_sub (dot k (scale a x)) (dot k (scale c y))]
  have hon := lift _ _ h bound
  refine ⟨hon,?_⟩
  have fee := (charge b v (dot k (scale a x)) (dot k (scale c y)) w u
    hb top val small carry hon).2
  have save := budget (scale a x) k b (u+b*dot k (scale a x)) (5760^2) non
    ((mul_le_of_le_one_right non hk).trans top) (by norm_num) fee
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
id: F2769
from: [I0415, F2685, F2686, F2692, F2693, F2765, F2768, E02870]
keywords: [causal lift, carried residual, Gated DeltaNet, stable integer width]

All modular comparisons lift in causal order, including those at
expiration. Each carry must also be linked to its actual predecessor. -/
theorem causal (T : ℕ) (x k q : ℕ → I → ℝ) (a c b v w : ℕ → ℝ) (l : ℕ → ℕ)
    (u z : ℕ → ℤ) (cap : T ≤ 1048576) (start : x 0 = 0)
    (step : ∀ t < T, l t ≤ t ∧ |a t| ≤ 1 ∧ |c t| ≤ 1/4096 ∧
      (b t=0 ∨ 1/256 ≤ b t) ∧ b t ≤ 1 ∧ |v t| ≤ 4096 ∧
      DeltaEnergy.sq (k t) ≤ 1 ∧ DeltaEnergy.sq (q t) ≤ 1 ∧
      x (t+1) = (fun i => a t*x t i+k t i*u t) ∧
      (-(1/2:ℝ) ≤ w t ∧ w t < 1/2) ∧
      checked (b t*(v t-predict (x t) (x (l t)) (k t) (a t) (c t))+w t) (u t) ∧
      checked (predict (x (t+1)) (x (l t)) (q t) 1 (c t)) (z t)) :
    (∀ t ≤ T, DeltaEnergy.sq (x t) ≤ t*5760^2) ∧
    ∀ t < T, nearest (b t*(v t-predict (x t) (x (l t)) (k t) (a t) (c t))+w t) (u t) ∧
      nearest (predict (x (t+1)) (x (l t)) (q t) 1 (c t)) (z t) := by
  have energy (n : ℕ) (hn : n ≤ T) : DeltaEnergy.sq (x n) ≤ n*5760^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero => simp [start,DeltaEnergy.sq]
      | succ t =>
        obtain ⟨hl,ha,hc,hb,top,hv,hk,_,eq,carry,check,_⟩ := step t hn
        rw [eq,Nat.cast_succ]
        exact (advance _ _ _ _ _ _ _ _ _ _ _ hl (by omega)
          (ih t (by omega) (by omega)) (ih (l t) (by omega) (by omega))
          hk ha hc hb top hv carry check).2
  refine ⟨energy,fun t ht => ?_⟩
  obtain ⟨hl,ha,hc,hb,top,hv,hk,hq,_,carry,check,out⟩ := step t ht
  have old := energy (l t) (by omega)
  exact ⟨(advance _ _ _ _ _ _ _ _ _ _ _ hl (by omega) (energy t ht.le)
    old hk ha hc hb top hv carry check).1,
    query _ _ _ _ _ _ _ (by omega) (by omega) (energy (t+1) ht) old hq hc out⟩

/--
id: F2770
from: [I0415, F2678, F2681, F2764, E02869]
keywords: [shifted read, successor coefficient, scalar projection, clock carry]

Under a product time and value mask, the preceding read uses the
successor coefficient on the same two projected words. -/
theorem shift {R : Type*} [CommRing R] (T : ℕ)
    (A J : ℕ → R) (B : I → R) (h a : ℕ → I → R) :
    (∑ i ∈ range T, ∑ v, (A (i+1)*B v)*
      (8*J (i+1)*(32768*h i v + a i v))) =
      ∑ i ∈ range T, (8*A (i+1)*J (i+1))*
        (32768*(∑ v, B v*h i v)+(∑ v, B v*a i v)) := by
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum,← sum_add_distrib,mul_sum]
  exact sum_congr rfl fun v _ => by ring

/--
id: F2771
from: [I0415, F2764, F2765, E02872]
keywords: [signed error feedback, half-open interval, midpoint, exact shift]

Either sign of a midpoint carry stays strictly inside the interval.
The shift needed for every surviving clock transition is exact. -/
theorem midpoint (s h a E w : ℤ) (j : ℕ) (hj : j ≤ 12) (sgn : w=1 ∨ w= -1)
    (hh : -8*s ≤ h ∧ h < 8*s) (ha : SharedDivisor.low 32768 a)
    (hr : SharedDivisor.low 32768 (E-32768*32768*h-32768*a)) :
    let H := 32768*32768*h+32768*a+16384;
    -(2^34*s) < 2*(w*H) ∧ 2*(w*H) < 2^34*s ∧ |E-H| ≤ 16384 ∧ (2:ℤ)^j ∣ w*H := by
  dsimp
  have hh' := (pieces s h a E j hj hh ha hr).2.2.2.2.1
  have two : (2:ℤ)^j ∣ 16384 := by
    rw [show (16384:ℤ)=2^14 by decide]
    exact pow_dvd_pow _ (by omega)
  have hit := dvd_mul_of_dvd_right (dvd_add hh' two) w
  unfold SharedDivisor.low at *
  refine ⟨?_,?_,abs_le.mpr ?_,hit⟩ <;> rcases sgn with rfl | rfl <;> omega

/--
id: F2772
from: [I0415, F2763, F2771, E02872]
keywords: [key polarity, signed dot product, tie, common range table]

Given a bounded signed inner product, the Boolean and one reused
15-bit test force the sign bit, including a zero tie. -/
theorem polarity (x p : ℤ) (cap : |x| ≤ 16384) :
    ((p=0 ∨ p=1) ∧ SharedDivisor.low 32768 (x+32768*p)) ↔
    p = if x < 0 then 1 else 0 := by
  rw [abs_le] at cap
  unfold SharedDivisor.low
  split <;> omega

end Akita.ClockCarry
