import Akita.WindowRadix
import Akita.DeltaForgetting

/-! I0424. Causal lift with a shorter window and an unexpired comparison state. -/
namespace Akita.WindowEnvelope
open Finset Readback DeltaEnergy DeltaLift
noncomputable section
variable {I : Type*} [Fintype I]

def good (x r : I → ℝ) (g A S : ℝ) :=
  ∃ y : I → ℝ, DeltaEnergy.sq y ≤ (4097*g)^2*S ∧ DeltaEnergy.sq (x-r-y) ≤ (3*A)^2

/--
id: F2863
from: [I0424, F2694, F2696]
keywords: [expired writes, scaled prefix, energy, recurrent state]

Apply the clock multiplier to a squared norm bound.
-/
theorem scaled (x : I → ℝ) (a : ℝ) :
    DeltaEnergy.sq (scale a x) = a^2*DeltaEnergy.sq x := by
  simp only [DeltaEnergy.sq,scale,mul_pow,mul_sum]

/--
id: F2864
from: [I0424, F2694, F2696, F2863]
keywords: [expired prefix, jump, geometric bound, prediction error]

At an unchanged cutoff the scaled deletion cancels. At a jump the previous allowance
shrinks by at least a factor of two before adding the new deletion.
-/
theorem pre (x r y t : I → ℝ) (a A B : ℝ) (ha : 0 ≤ a)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (old : DeltaEnergy.sq (x-r-y) ≤ (3*A)^2)
    (hr : DeltaEnergy.sq r ≤ A^2) (ht : DeltaEnergy.sq t ≤ B^2)
    (advance : (t=scale a r ∧ a*A ≤ B) ∨ 2*a*A ≤ B) :
    DeltaEnergy.sq (scale a x-t-scale a y) ≤ (3*B)^2 := by
  have tr : DeltaEnergy.sq (scale a (x-r-y)) ≤ (3*(a*A))^2 := by
    rw [scaled]
    exact (mul_le_mul_of_nonneg_left old (sq_nonneg a)).trans_eq (by ring)
  rcases advance with ⟨rfl,inc⟩ | jump
  · rw [show scale a x-scale a r-scale a y=scale a (x-r-y) by
      funext i; simp only [Pi.sub_apply,scale]; ring]
    exact tr.trans (by gcongr)
  have sr : DeltaEnergy.sq (scale a r) ≤ (a*A)^2 := by
    rw [scaled,mul_pow]
    exact mul_le_mul_of_nonneg_left hr (sq_nonneg _)
  have extra := DeltaForgetting.triangle t _ _ _ hB (mul_nonneg ha hA) ht sr
  have both := DeltaForgetting.triangle _ _ _ _ (by positivity) (by positivity) tr extra
  rw [show scale a x-t-scale a y=scale a (x-r-y)-(t-scale a r) by
    funext i; simp only [Pi.sub_apply,scale]; ring]
  apply both.trans
  exact pow_le_pow_left₀ (by positivity) (by linarith) 2

/--
id: F2865
from: [I0424, F1114, F2784]
keywords: [directional read, dot product, energy]

A direction of norm at most one does not increase the squared allowance.
-/
theorem direction (k x : I → ℝ) (key : DeltaEnergy.sq k ≤ 1) :
    (dot k x)^2 ≤ DeltaEnergy.sq x := by
  have cs : (dot k x)^2 ≤ DeltaEnergy.sq k * DeltaEnergy.sq x :=
    sum_mul_sq_le_sq_mul_sq univ k x
  exact cs.trans (mul_le_of_le_one_left (sum_nonneg fun _ _ => sq_nonneg _) key)

/--
id: F2866
from: [I0424, F2687, F2785, F2864, F2865]
keywords: [innovation, dynamic range, prediction, causal induction]

Use the joint budget of the current input and decayed history before adding
the expiration allowance. The sum is inside the same signed lifting box.
-/
theorem target (k z y : I → ℝ) (v g R B : ℝ) (hv : |v| ≤ 4096)
    (cap : g^2*(1+R) ≤ 1048576) (key : DeltaEnergy.sq k ≤ 1)
    (old : DeltaEnergy.sq y ≤ (4097*g)^2*R)
    (dev : DeltaEnergy.sq (z-y) ≤ (3*B)^2) (lim : 0 ≤ B ∧ B ≤ 150000) :
    |g*v-dot k z| ≤ 6400000 := by
  have cy := (direction k y key).trans old
  have cv : (g*v)^2 ≤ (4097*g)^2 := by
    have e : v^2 ≤ (4097:ℝ)^2 := by nlinarith [sq_abs v, abs_nonneg v]
    rw [mul_pow,mul_pow,mul_comm ((4097:ℝ)^2)]
    exact mul_le_mul_of_nonneg_left e (sq_nonneg _)
  have a : (g*v-dot k y)^2 ≤ 2*4097^2*1048576 := by
    linarith only [cy,cv,sq_nonneg (g*v+dot k y),
      mul_le_mul_of_nonneg_left cap (show (0:ℝ) ≤ 4097^2 by norm_num)]
  have b : |g*v-dot k y| ≤ 5950000 := by nlinarith only [a,sq_abs (g*v-dot k y)]
  have dz := (direction k (z-y) key).trans dev
  have d : |dot k (z-y)| ≤ 3*B := by
    nlinarith only [dz,lim.1,sq_abs (dot k (z-y))]
  have e : g*v-dot k z=g*v-dot k y-dot k (z-y) := by
    simp only [dot,Pi.sub_apply,mul_sub,sum_sub_distrib]
    ring
  rw [e]
  apply (abs_sub ..).trans
  linarith [lim.2]

/--
id: F2867
from: [I0424, F2694, F2864]
keywords: [uniform prefix, bootstrap, moving window, expiration]

The same 4.8 million bound controls the full prefix and post-write window
when the omission allowance is at most 150000.
-/
theorem close (x r : I → ℝ) (g A S : ℝ) (h : good x r g A S)
    (room : g^2*S ≤ 1048576) (lim : 0 ≤ A ∧ A ≤ 150000)
    (tail : DeltaEnergy.sq r ≤ A^2) :
    DeltaEnergy.sq x ≤ 4800000^2 ∧ DeltaEnergy.sq (x-r) ≤ 4800000^2 := by
  obtain ⟨y,hy,dev⟩ := h
  have short : DeltaEnergy.sq y ≤ (4097*1024)^2 := by
    linarith only [hy, mul_le_mul_of_nonneg_left room (show (0:ℝ) ≤ 4097^2 by norm_num)]
  have win : DeltaEnergy.sq (x-r) ≤ (4097*1024+3*A)^2 := by
    have rev : DeltaEnergy.sq (y-(x-r)) ≤ (3*A)^2 := by
      rwa [show y-(x-r)=-(x-r-y) by abel,show DeltaEnergy.sq (-(x-r-y))=
        DeltaEnergy.sq (x-r-y) by simp only [DeltaEnergy.sq,Pi.neg_apply,neg_sq]]
    simpa using DeltaForgetting.triangle _ _ _ _ (by norm_num) (by linarith [lim.1]) short rev
  have all : DeltaEnergy.sq x ≤ (4097*1024+3*A+A)^2 := by
    have neg : DeltaEnergy.sq (-r) ≤ A^2 := by simpa [DeltaEnergy.sq] using tail
    simpa using DeltaForgetting.triangle _ _ _ _ (by linarith [lim.1]) lim.1 win neg
  constructor
  · exact all.trans (pow_le_pow_left₀ (by linarith [lim.1]) (by linarith [lim.2]) 2)
  · exact win.trans (pow_le_pow_left₀ (by linarith [lim.1]) (by linarith [lim.2]) 2)

/--
id: F2868
from: [I0424, F2674, F2687, F2695, F2786, F2863, F2864, F2866]
keywords: [unexpired comparison, common drive, gated innovation, discounted mass]

Lift the innovation with only the earlier invariant. The same realized drive then
updates the full-memory reference. Its energy charge is independent of the deletion.
-/
theorem update (x r t k : I → ℝ) (g S A B a b v : ℝ) (u : ℤ)
    (old : good x r g A S) (hg : 1 ≤ g) (ha : 0 ≤ a) (hA : 0 ≤ A)
    (hB : 0 ≤ B ∧ B ≤ 150000) (hr : DeltaEnergy.sq r ≤ A^2) (ht : DeltaEnergy.sq t ≤ B^2)
    (jump : (t=scale a r ∧ a*A ≤ B) ∨ 2*a*A ≤ B) (hb : 0 ≤ b) (top : b ≤ 1)
    (hv : |v| ≤ 4096) (key : DeltaEnergy.sq k ≤ 1)
    (cap : g^2*(1+a^2*S) ≤ 1048576) (check : checked (g*v-dot k (scale a x-t)) u) :
    nearest (g*v-dot k (scale a x-t)) u ∧
    good (fun i => a*x i+k i*(b*u)) t g B (a^2*S+b) := by
  obtain ⟨y,hy,hdev⟩ := old
  let z := scale a x-t
  let m := dot k z
  have prev : DeltaEnergy.sq (scale a y) ≤ (4097*g)^2*(a^2*S) := by
    rw [scaled]
    exact (mul_le_mul_of_nonneg_left hy (sq_nonneg a)).trans_eq (by ring)
  have dev := pre x r y t a A B ha hA hB.1 hdev hr ht jump
  have hon := lift _ _ check (target _ _ _ _ _ _ _ hv cap key prev dev hB)
  refine ⟨hon,write (scale a y) k b (b*(u+m)),?_,?_⟩
  · have drive : |(u:ℝ)+m| ≤ 4097*g := by
      change nearest (g*v-m) u at hon
      obtain ⟨lo,hi⟩ := hon
      rw [abs_le] at hv ⊢
      constructor <;> nlinarith
    have paid : (b*(u+m))^2 ≤ b*((4097*g)^2*b) := by
      rw [mul_pow]
      have h := pow_le_pow_left₀ (abs_nonneg _) drive 2
      rw [sq_abs] at h
      nlinarith only [mul_le_mul_of_nonneg_left h (sq_nonneg b)]
    have save := budget (scale a y) k b _ ((4097*g)^2*b) hb
      ((mul_le_of_le_one_right hb key).trans top) (by positivity) paid
    linarith only [save,prev]
  · have same : (fun i => a*x i+k i*(b*u))-t = write z k b (b*(u+m)) := by
      funext i
      simp only [write,m,z,Pi.sub_apply,scale]
      ring
    rw [same]
    exact (DeltaForgetting.common _ _ _ _ _ hb
      ((mul_le_of_le_one_right hb key).trans top)).trans dev

/--
id: F2869
from: [I0424, F2685, F2863, F2867]
keywords: [stale prefix, deletion, recurrence, norm budget]

Lift an older prefix into the current deletion bound.
-/
theorem deleted (x : I → ℝ) (c A : ℝ) (weight : |c| * 4800000 ≤ A)
    (bound : DeltaEnergy.sq x ≤ 4800000^2) :
    DeltaEnergy.sq (scale c x) ≤ A^2 := by
  rw [scaled]
  have b := pow_le_pow_left₀ (by positivity) weight 2
  rw [mul_pow,sq_abs] at b
  exact (mul_le_mul_of_nonneg_left bound (sq_nonneg _)).trans b

/--
id: F2870
from: [I0424, F2687, F2787, F2865, F2867, F2868, F2869]
keywords: [moving window, causal induction, modular lift, complete read, Akita]

A deletion must be a scaled prefix from an already checked time. The old
comparison state is existential and need never be committed to the proof.
-/
theorem causal (T : ℕ) (g : ℝ) (x r k q : ℕ → I → ℝ) (a b v A S : ℕ → ℝ)
    (u o : ℕ → ℤ) (hg : 1 ≤ g) (start : x 0=0) (clean : r 0=0) (init : S 0=0)
    (range : ∀ i ≤ T, 0 ≤ A i ∧ A i ≤ 150000)
    (space : ∀ i ≤ T, g^2*S i ≤ 1048576)
    (step : ∀ i < T, 0 ≤ a i ∧ 0 ≤ b i ∧ b i ≤ 1 ∧ |v i| ≤ 4096 ∧
      DeltaEnergy.sq (k i) ≤ 1 ∧ DeltaEnergy.sq (q i) ≤ 1 ∧
      S (i+1)=a i^2*S i+b i ∧ g^2*(1+a i^2*S i) ≤ 1048576 ∧
      (∃ j ≤ i, ∃ c, |c| * 4800000 ≤ A (i+1) ∧ r (i+1)=scale c (x j)) ∧
      ((r (i+1)=scale (a i) (r i) ∧ a i*A i ≤ A (i+1)) ∨ 2*a i*A i ≤ A (i+1)) ∧
      x (i+1)=(fun j => a i*x i j+k i j*(b i*u i)) ∧
      checked (g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) (u i) ∧
      checked (dot (q i) (x (i+1)-r (i+1))) (o i)) :
    (∀ i ≤ T, DeltaEnergy.sq (x i) ≤ 4800000^2) ∧
    ∀ i < T, nearest (g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) (u i) ∧
      nearest (dot (q i) (x (i+1)-r (i+1))) (o i) := by
  have ind (n : ℕ) (hn : n ≤ T) : good (x n) (r n) g (A n) (S n) ∧
      DeltaEnergy.sq (r n) ≤ (A n)^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero =>
        refine ⟨⟨0,?_,?_⟩,?_⟩ <;> simp [DeltaEnergy.sq,start,clean,init,sq_nonneg]
      | succ i =>
        obtain ⟨ha,hb,top,hv,hk,_,hs,cap,⟨j,hj,c,hc,eq⟩,jump,hx,test,_⟩ := step i hn
        obtain ⟨cur,hr⟩ := ih i (by omega) (by omega)
        obtain ⟨old,prior⟩ := ih j (by omega) (by omega)
        have ht : DeltaEnergy.sq (r (i+1)) ≤ (A (i+1))^2 := by
          rw [eq]
          exact deleted _ _ _ hc (close _ _ _ _ _ old (space _ (by omega))
            (range _ (by omega)) prior).1
        refine ⟨?_,ht⟩
        rw [hx,hs]
        exact (update _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i (by omega)).1
          (range _ hn) hr ht jump hb top hv hk cap test).2
  have both (n : ℕ) (hn : n ≤ T) := close _ _ _ _ _ (ind n hn).1 (space n hn)
    (range n hn) (ind n hn).2
  refine ⟨fun i hi => (both i hi).1,fun i hi => ?_⟩
  obtain ⟨ha,hb,top,hv,hk,hq,_,cap,_,jump,_,test,read⟩ := step i hi
  obtain ⟨cur,hr⟩ := ind i hi.le
  have ht := (ind (i+1) hi).2
  refine ⟨(update _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i hi.le).1
    (range _ hi) hr ht jump hb top hv hk cap test).1,lift _ _ read ?_⟩
  have bound := (direction _ _ hq).trans (both (i+1) hi).2
  nlinarith only [bound,sq_abs (dot (q i) (x (i+1)-r (i+1)))]

def allowance (W : ℕ) (H s : ℝ) := 4800000*H/(2^W*s)

/--
id: F2871
from: [I0424, F2867, F2870]
keywords: [window width, short mantissa, omission budget]

Five or more exponent bits of history suffice for the chosen deletion allowance.
-/
theorem room (W : ℕ) (H s : ℝ) (hw : 5 ≤ W) (hp : 0 < H) (hs : H ≤ s) :
    0 ≤ allowance W H s ∧ allowance W H s ≤ 150000 := by
  have h := hp.trans_le hs
  have b : (2:ℝ)^5*s ≤ 2^W*s := mul_le_mul_of_nonneg_right
    (pow_le_pow_right₀ (by norm_num) hw) h.le
  unfold allowance
  refine ⟨by positivity,(div_le_iff₀ (by positivity)).mpr ?_⟩
  linarith

/--
id: F2872
from: [I0424, F2685, F2869, F2870]
keywords: [stale prefix, decayed multiplier, omitted clock]

Use the actual mantissa at the read to bound the weight of any expired prefix.
-/
theorem omission (W i j : ℕ) (H s t : ℝ) (hp : 0 < H) (hs : 0 ≤ s)
    (cap : s ≤ 2*H) (ht : 0 < t) (past : i+W < j) :
    |2^i*s/(2^j*t)| * 4800000 ≤ allowance W H t := by
  have prev := DeltaClock.stale _ _ _ _ _ hp cap past
  rw [abs_of_nonneg (by positivity)]
  calc
    _ = (2^i*s/(2^j*H))*(4800000*H/t) := by field_simp
    _ ≤ (1/(2:ℝ)^W)*(4800000*H/t) :=
      mul_le_mul_of_nonneg_right prev (by positivity)
    _ = allowance W H t := by unfold allowance; field_simp

/--
id: F2873
from: [I0424, F2864, F2870]
keywords: [relative clock, geometric contraction, equal exponent, exponent jump]

If the exponent increases, the old normalized allowance is at most half the new one.
Equal exponents scale it exactly.
-/
theorem transition (W i j : ℕ) (H s t : ℝ) (hp : 0 < H) (hs : 0 < s)
    (ht : 0 < t) (mono : i ≤ j) :
    let a := 2^i*s/(2^j*t)
    (i=j ∧ a*allowance W H s = allowance W H t) ∨
      (i<j ∧ 2*a*allowance W H s ≤ allowance W H t) := by
  dsimp
  rcases mono.eq_or_lt with rfl|inc
  · left
    refine ⟨rfl,?_⟩
    unfold allowance
    field_simp
  right
  refine ⟨inc,?_⟩
  have cap : (2:ℝ)^(i+1) ≤ 2^j := pow_le_pow_right₀ (by norm_num) inc
  have h : 0 < allowance W H t := by unfold allowance; positivity
  calc
    _ = (2^(i+1)/2^j)*allowance W H t := by
      unfold allowance
      rw [pow_succ]
      field_simp
    _ ≤ _ := mul_le_of_le_one_left h.le ((div_le_one (by positivity)).mpr cap)

end
end Akita.WindowEnvelope
