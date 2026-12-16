import Akita.ClockCarry

/-! I0417. Put the integer gate on the rank-one write, after rounding
the innovation. Both reads now use the same divisor. -/
namespace Akita.DeltaInnovation
open Readback DeltaEnergy DeltaLift Finset
noncomputable section

def rate (g : ℝ) := 4100*g+1400
def room (g S : ℝ) := 0 ≤ S ∧ g^2*S ≤ 1048576

variable {I : Type*} [Fintype I]

private theorem scaleEq (a : ℝ) (x : I → ℝ) :
    DeltaEnergy.sq (scale a x) = a^2*DeltaEnergy.sq x := by
  unfold DeltaEnergy.sq scale
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by ring

/--
id: F2783
from: [I0417, F2674, F2689, E02884]
keywords: [effective history, gate mass, recurrent state, memory bound]

A discounted gate-mass budget controls the state norm independently
of the number of writes. -/
theorem envelope (g S : ℝ) (hg : 1 ≤ g) (hs : room g S) :
    (rate g)^2*S ≤ 5632000^2 := by
  have small : (rate g)^2 ≤ 5500^2*g^2 := by
    rw [← mul_pow]
    unfold rate
    exact pow_le_pow_left₀ (by positivity) (by linarith) _
  apply (mul_le_mul_of_nonneg_right small hs.1).trans
  rw [mul_assoc]
  linarith only [hs.2]

/--
id: F2784
from: [I0417, F1114, F2689, F2783, E02884]
keywords: [integer lift, directional read, Gated DeltaNet, expired prefix]

One norm cap bounds both the post-write read and a stale read at
its actual attenuation. -/
theorem read (x k : I → ℝ) (g S a : ℝ) (hg : 1 ≤ g) (space : room g S)
    (old : DeltaEnergy.sq x ≤ (rate g)^2*S) (key : DeltaEnergy.sq k ≤ 1) :
    |dot k (scale a x)| ≤ |a| * 5632000 := by
  have cs : (dot k x)^2 ≤ DeltaEnergy.sq k * DeltaEnergy.sq x :=
    sum_mul_sq_le_sq_mul_sq univ k x
  have cap := mul_le_of_le_one_left
    (show 0 ≤ DeltaEnergy.sq x from sum_nonneg fun _ _ => sq_nonneg _) key
  have bound : |dot k x| ≤ 5632000 := by
    have h := cs.trans (cap.trans (old.trans (envelope g S hg space)))
    nlinarith only [h,sq_abs (dot k x)]
  rw [show dot k (scale a x)=a*dot k x by
    unfold dot scale
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring,abs_mul]
  exact mul_le_mul_of_nonneg_left bound (abs_nonneg _)

/--
id: F2785
from: [I0417, F2687, F2783, E02884]
keywords: [fine grid, innovation, refined integer, range frontier]

For a large scale charge the current value and old prefix together.
The update target remains in the rational lift interval. -/
theorem target (g S v u r : ℝ) (hg : 1 ≤ g) (hs : 0 ≤ S)
    (cap : g^2*(1+S) ≤ 1048576) (val : |v| ≤ 4096)
    (past : u^2 ≤ (rate g)^2*S) (tail : |r| ≤ 1375) :
    |g*v-(u-r)| ≤ 6400000 := by
  have sum : |g*v| + |u| ≤ 6398625 := by
    rw [abs_mul,abs_of_pos (by linarith : 0 < g)]
    have top : g*|v| ≤ 4096*g := by nlinarith
    by_cases small : g ≤ 128
    · have size := envelope g S hg ⟨hs,by nlinarith [sq_nonneg g]⟩
      have bound : |u| ≤ 5632000 := by nlinarith only [past,size,sq_abs u]
      linarith
    have hg' : (rate g)^2 ≤ 4200^2*g^2 := by
      rw [← mul_pow]
      unfold rate
      exact pow_le_pow_left₀ (by positivity) (by linarith) _
    have pair : (4096*g)^2 + u^2 ≤ 4200^2*1048576 := by
      nlinarith only [mul_le_mul_of_nonneg_right hg' hs,past,cap,sq_nonneg g]
    have twice : (4096*g+|u|)^2 ≤ 2*(4200^2*1048576) := by
      nlinarith only [pair,sq_nonneg (4096*g-|u|),sq_abs u]
    have : 4096*g+|u| ≤ 6398625 := by nlinarith only [twice]
    linarith
  exact (abs_sub ..).trans (by linarith only [sum,abs_sub u r,tail])

/--
id: F2786
from: [I0417, F2674, F2687, F2784, F2785, E02881, E02884]
keywords: [ungated innovation, full prefix, discounted gate, rounding error]

First lift the ungated target. The gate multiplies the integer write,
so the squared energy allowance is proportional to that gate. -/
theorem advance (x y k : I → ℝ) (a c b v g S L : ℝ) (u : ℤ)
    (hg : 1 ≤ g) (hs : 0 ≤ S) (space : room g L) (cap : g^2*(1+a^2*S) ≤ 1048576)
    (old : DeltaEnergy.sq x ≤ (rate g)^2*S) (stale : DeltaEnergy.sq y ≤ (rate g)^2*L)
    (hk : DeltaEnergy.sq k ≤ 1) (hc : |c| ≤ 1/4096) (gate : 0 ≤ b) (top : b ≤ 1)
    (hv : |v| ≤ 4096) (check : checked (g*v-predict x y k a c) u) :
    nearest (g*v-predict x y k a c) u ∧
    DeltaEnergy.sq (fun i => a*x i+k i*(b*u)) ≤ (rate g)^2*(a^2*S+b) := by
  let m := dot k (scale a x)
  let r := dot k (scale c y)
  have tail : |r| ≤ 1375 := by
    have := read y k g L c hg space stale hk
    unfold r
    linarith only [this,hc]
  have past : m^2 ≤ (rate g)^2*(a^2*S) := by
    have cs : m^2 ≤ DeltaEnergy.sq k * DeltaEnergy.sq (scale a x) :=
      sum_mul_sq_le_sq_mul_sq univ k (scale a x)
    apply (cs.trans (mul_le_of_le_one_left
      (show 0 ≤ DeltaEnergy.sq (scale a x) from sum_nonneg fun _ _ => sq_nonneg _) hk)).trans
    rw [scaleEq]
    nlinarith only [mul_le_mul_of_nonneg_left old (sq_nonneg a)]
  have hon := lift _ _ check (target g (a^2*S) v m r hg (by positivity) cap hv past tail)
  refine ⟨hon,?_⟩
  have drive : |(u:ℝ)+m| ≤ rate g := by
    change nearest (g*v-(m-r)) u at hon
    obtain ⟨lo,hi⟩ := hon
    rw [abs_le] at tail hv ⊢
    unfold rate
    constructor <;> nlinarith
  have paid : (b*(u+m))^2 ≤ b*((rate g)^2*b) := by
    rw [mul_pow]
    have h := pow_le_pow_left₀ (abs_nonneg _) drive 2
    rw [sq_abs] at h
    nlinarith only [mul_le_mul_of_nonneg_left h (sq_nonneg b)]
  have save := budget (scale a x) k b (b*(u+m)) ((rate g)^2*b) gate
    ((mul_le_of_le_one_right gate hk).trans top) (by positivity) paid
  have same : write (scale a x) k b (b*(u+m)) = fun i => a*x i+k i*(b*u) := by
    funext i
    unfold m write
    simp only [scale]
    ring
  rw [same,scaleEq] at save
  nlinarith only [save,mul_le_mul_of_nonneg_left old (sq_nonneg a)]

/--
id: F2787
from: [I0417, F2687, F2692, F2784, F2786, E02883]
keywords: [causal lift, refined value grid, rank one, Gated DeltaNet]

Both reads can use the old update divisor. The gate can be any real
number in the unit interval for this range argument. -/
theorem causal (T : ℕ) (g : ℝ) (x k q : ℕ → I → ℝ) (a c b v S : ℕ → ℝ)
    (l : ℕ → ℕ) (u z : ℕ → ℤ) (hg : 1 ≤ g) (start : x 0=0)
    (space : ∀ i ≤ T, room g (S i))
    (step : ∀ i < T, l i ≤ i ∧ |c i| ≤ 1/4096 ∧ 0 ≤ b i ∧ b i ≤ 1 ∧
      |v i| ≤ 4096 ∧ DeltaEnergy.sq (k i) ≤ 1 ∧ DeltaEnergy.sq (q i) ≤ 1 ∧
      S (i+1)=a i^2*S i+b i ∧ g^2*(1+a i^2*S i) ≤ 1048576 ∧
      x (i+1) = (fun j => a i*x i j+k i j*(b i*u i)) ∧
      checked (g*v i-predict (x i) (x (l i)) (k i) (a i) (c i)) (u i) ∧
      checked (predict (x (i+1)) (x (l i)) (q i) 1 (c i)) (z i)) :
    (∀ i ≤ T, DeltaEnergy.sq (x i) ≤ (rate g)^2*S i) ∧
    ∀ i < T, nearest (g*v i-predict (x i) (x (l i)) (k i) (a i) (c i)) (u i) ∧
      nearest (predict (x (i+1)) (x (l i)) (q i) 1 (c i)) (z i) := by
  have energy (n : ℕ) (hn : n ≤ T) : DeltaEnergy.sq (x n) ≤ (rate g)^2*S n := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero =>
        simpa [start,DeltaEnergy.sq] using mul_nonneg (sq_nonneg (rate g)) (space 0 hn).1
      | succ i =>
        obtain ⟨hl,hc,hb,top,hv,hk,_,hs,cap,eq,check,_⟩ := step i hn
        rw [eq,hs]
        exact (advance _ _ _ _ _ _ _ _ _ _ _ hg (space i (by omega)).1
          (space (l i) (by omega)) cap (ih i (by omega) (by omega))
          (ih (l i) (by omega) (by omega)) hk hc hb top hv check).2
  refine ⟨energy,fun i hi => ?_⟩
  obtain ⟨hl,hc,hb,top,hv,hk,hq,_,cap,_,check,out⟩ := step i hi
  have prior := energy (l i) (by omega)
  refine ⟨(advance _ _ _ _ _ _ _ _ _ _ _ hg (space i hi.le).1
    (space (l i) (by omega)) cap (energy i hi.le) prior hk hc hb top hv check).1,?_⟩
  apply lift _ _ out
  have post := read _ _ _ _ 1 hg (space (i+1) hi) (energy (i+1) hi) hq
  have old := read _ _ _ _ (c i) hg (space (l i) (by omega)) prior hq
  rw [abs_one] at post
  unfold predict
  apply (abs_sub ..).trans
  linarith only [post,old,hc]

/--
id: F2788
from: [I0417, F2687, E02881, E02883]
keywords: [translation, innovation, nearest rounding, negative tie]

Compute one signed read, then add the refined integer value exactly.
The sign is inside the round. -/
theorem translate (x : ℝ) (v u : ℤ) : nearest (v-x) u ↔ nearest (-x) (u-v) := by
  unfold nearest
  rw [Int.cast_sub,show (v:ℝ)-x-u = -x-((u:ℝ)-v) by ring]

/--
id: F2789
from: [I0417, F2680, F2681, F2684, F2788, E02881]
keywords: [gate placement, one projected update, causal band, Akita]

One projected innovation is multiplied by its gate regardless of
how many value columns share that key and gate. -/
theorem project {R J : Type*} [CommRing R] [Fintype J] {n : ℕ}
    (l : Fin n → Fin n) (k a b : Fin n → I → R) (g : Fin n → R)
    (v : Fin n → J → R) (u : J → R) :
    ∑ j, u j * ∑ t, (dot (a t) (DeltaBand.before l k (fun i => g i * v i j) t) +
      dot (b t) (DeltaBand.after l k (fun i => g i * v i j) t)) =
      ∑ i, (g i * dot u (v i)) * dot (k i) (DeltaBand.carry l a b i) := by
  rw [DeltaBand.reduce l k a b (fun i j => g i * v i j) u]
  refine sum_congr rfl fun i _ => ?_
  congr 1
  unfold dot
  rw [mul_sum]
  exact sum_congr rfl fun j _ => by ring

/--
id: F2790
from: [I0417, F2674, F2675, E02883, E02884]
keywords: [discounted rounding, gated innovation, energy stability, weak gate]

At identical inputs the drive error is multiplied by the gate. The
squared error costs that gate divided by four in refined units. -/
theorem deviation (x k : ℕ → I → ℝ) (a b e S : ℕ → ℝ) (T : ℕ)
    (start : x 0=0) (init : S 0=0)
    (ok : ∀ t < T, 0 ≤ b t ∧ b t*DeltaEnergy.sq (k t) ≤ 1 ∧ |e t| ≤ 1/2 ∧
      S (t+1)=(a t)^2*S t+b t ∧
      x (t+1)=write (scale (a t) (x t)) (k t) (b t) (b t*e t)) :
    DeltaEnergy.sq (x T) ≤ S T/4 := by
  induction T with
  | zero => simp [start,init,DeltaEnergy.sq]
  | succ t ih =>
    obtain ⟨gate,key,err,hs,step⟩ := ok t (by omega)
    have prior := ih fun i hi => ok i (by omega)
    have fee : (b t*e t)^2 ≤ b t*(b t/4) := by
      have small := pow_le_pow_left₀ (abs_nonneg _) err 2
      rw [sq_abs] at small
      nlinarith only [mul_le_mul_of_nonneg_left small (sq_nonneg (b t))]
    have h := budget (scale (a t) (x t)) (k t) _ _ _ gate key (by positivity) fee
    rw [scaleEq] at h
    rw [step,hs]
    nlinarith only [h,mul_le_mul_of_nonneg_left prior (sq_nonneg (a t))]

/--
id: F2791
from: [I0417, F2787, E02883, E02884]
keywords: [public context length, sufficient bound, precision frontier]

A public length cap suffices for every gate and allowed decay. -/
theorem length (S a b : ℕ → ℝ) (g : ℝ) (T : ℕ) (init : S 0=0)
    (cap : g^2*T ≤ 1048576)
    (ok : ∀ t < T, |a t| ≤ 1 ∧ 0 ≤ b t ∧ b t ≤ 1 ∧ S (t+1)=a t^2*S t+b t) :
    (∀ t ≤ T, room g (S t)) ∧ ∀ t < T, g^2*(1+a t^2*S t) ≤ 1048576 := by
  have lim (n : ℕ) (hn : n ≤ T) : 0 ≤ S n ∧ S n ≤ n := by
    induction n with
    | zero => simp [init]
    | succ t ih =>
      obtain ⟨bound,gate,top,step⟩ := ok t hn
      obtain ⟨pos,size⟩ := ih (by omega)
      have sq := pow_le_pow_left₀ (abs_nonneg _) bound 2
      rw [sq_abs,one_pow] at sq
      rw [step,Nat.cast_succ]
      exact ⟨by positivity,by nlinarith⟩
  constructor
  · intro t ht
    have localCap : S t ≤ T := (lim t ht).2.trans (by exact_mod_cast ht)
    exact ⟨(lim t ht).1,(mul_le_mul_of_nonneg_left localCap (sq_nonneg g)).trans cap⟩
  · intro t ht
    obtain ⟨pos,size⟩ := lim t ht.le
    have next : (t:ℝ)+1 ≤ T := by exact_mod_cast ht
    have sq := pow_le_pow_left₀ (abs_nonneg _) (ok t ht).1 2
    rw [sq_abs,one_pow] at sq
    exact (mul_le_mul_of_nonneg_left (show 1+a t^2*S t ≤ T by nlinarith)
      (sq_nonneg g)).trans cap

/--
id: F2792
from: [I0417, F2787, F2790, E02884, E02886]
keywords: [sliding exponent, gate mass, effective history, geometric bound]

A cap on sums of gates per equal exponent bounds the discounted mass.
The proof carries a scalar allowance through each exponent jump. -/
theorem groups (S a b s P : ℕ → ℝ) (r : ℝ) (T : ℕ)
    (init : S 0=0) (zero : P 0=0)
    (row : ∀ i ≤ T, 1 ≤ s i ∧ s i ≤ 2 ∧ 0 ≤ P i ∧ P i ≤ r)
    (ok : ∀ i < T, 0 ≤ b i ∧ S (i+1)=a i^2*S i+b i ∧
      ((P (i+1)=P i+b i ∧ s i ≤ s (i+1) ∧ s (i+1)*a i=s i) ∨
       (P (i+1)=b i ∧ 4*(s (i+1)*a i)^2 ≤ s i^2))) :
    0 ≤ S T ∧ 3*S T ≤ 7*r := by
  have inv (n : ℕ) (hn : n ≤ T) :
      0 ≤ S n ∧ 3*s n^2*(S n-P n) ≤ 4*r := by
    induction n with
    | zero =>
      have h := (row 0 hn).2.2
      rw [init,zero]
      simp only [sub_zero,mul_zero]
      constructor <;> linarith
    | succ i ih =>
      obtain ⟨pos,prior⟩ := ih (by omega)
      obtain ⟨lo,hi,np,cap⟩ := row i (by omega)
      obtain ⟨gate,ss,move⟩ := ok i hn
      rw [ss]
      refine ⟨by positivity,?_⟩
      rcases move with ⟨pp,up,same⟩ | ⟨pp,jump⟩
      · rw [pp]
        have le := pow_le_pow_left₀ (show 0 ≤ s i by linarith) up 2
        have equal : (s (i+1)*a i)^2 * S i = s i^2 * S i := by rw [same]
        nlinarith only [prior,equal,mul_le_mul_of_nonneg_right le np]
      · rw [pp]
        have h : s i^2*P i ≤ 4*r :=
          mul_le_mul (by nlinarith) cap np (by norm_num)
        nlinarith only [prior,h,mul_le_mul_of_nonneg_right jump pos]
  obtain ⟨non,h⟩ := inv T le_rfl
  obtain ⟨lo,_,np,cap⟩ := row T le_rfl
  refine ⟨non,?_⟩
  rcases le_total (S T) (P T) with small | big
  · linarith
  have one : 1 ≤ s T^2 := by nlinarith
  nlinarith only [h,cap,mul_le_mul_of_nonneg_right one (sub_nonneg.mpr big)]

/--
id: F2793
from: [I0417, F2787, F2792, E02884]
keywords: [length independent, public cap, weak gate, precision frontier]

The gate budget supplies both range hypotheses in the causal lift,
without an assumption on total length. -/
theorem sufficient (g S a r : ℝ) (hs : 0 ≤ S) (bound : 3*S ≤ 7*r)
    (ha : |a| ≤ 1) (limit : g^2*(3+7*r) ≤ 3*1048576) :
    room g S ∧ g^2*(1+a^2*S) ≤ 1048576 := by
  have small := pow_le_pow_left₀ (abs_nonneg a) ha 2
  rw [sq_abs,one_pow] at small
  have cut := mul_le_mul_of_nonneg_right small hs
  have h := mul_le_mul_of_nonneg_left bound (sq_nonneg g)
  exact ⟨⟨hs,by nlinarith only [limit,h,sq_nonneg g]⟩,
    by nlinarith only [cut,limit,h,mul_le_mul_of_nonneg_left cut (sq_nonneg g)]⟩

end
end Akita.DeltaInnovation
