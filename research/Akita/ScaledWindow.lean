import Akita.PrimeInnovation

/-! I0483. Bound the genuine trajectory first. Apply the orbit certificate
at the first putative disagreement in a later field calculation. -/
namespace Akita.ScaledWindow
open Readback DeltaEnergy WindowEnvelope PrimeInnovation
noncomputable section
variable {I : Type*} [Fintype I]

def unit (M : ℝ) (u : ℤ) : ℝ := 2147483893*u/M
def rn (m : ℤ) := (m+1073741946)/2147483893

/--
id: F3297
from: [I0483, F3294, F3296, E03438]
keywords: [real innovation, clock unit, nearest division, exact trajectory]

No bound on the state is needed to transfer the honest rounding error.
-/
theorem error (x M : ℝ) (m : ℤ) (hm : (m:ℝ)=M*x) (lo : 2147483893 ≤ M) :
    |x-unit M (rn m)| ≤ 1/2 := by
  have b : |m-2147483893*rn m| ≤ 1073741946 := by
    unfold rn
    rw [abs_le]
    omega
  have t := PrimeInnovation.units (m:ℝ) M (rn m) lo (by exact_mod_cast b)
  rw [hm,mul_div_cancel_left₀ _ (by linarith)] at t
  exact t

/--
id: F3298
from: [I0483, F2674, F2695, F2863, F2864, F2866, F2868, E03438]
keywords: [expiration, innovation, nonexpansive update, real drive, causal bound]

The same comparison step works for any real innovation within half a unit.
The prediction bound uses no current rounding relation.
-/
theorem step (x r t k : I → ℝ) (g S A B a b v u : ℝ)
    (old : good x r g A S) (hg : 1 ≤ g) (ha : 0 ≤ a) (hA : 0 ≤ A)
    (hB : 0 ≤ B ∧ B ≤ 150000) (hr : DeltaEnergy.sq r ≤ A^2) (ht : DeltaEnergy.sq t ≤ B^2)
    (jump : (t=scale a r ∧ a*A ≤ B) ∨ 2*a*A ≤ B) (hb : 0 ≤ b) (top : b ≤ 1)
    (hv : |v| ≤ 4096) (key : DeltaEnergy.sq k ≤ 1)
    (cap : g^2*(1+a^2*S) ≤ 1048576)
    (err : |g*v-dot k (scale a x-t)-u| ≤ 1/2) :
    |g*v-dot k (scale a x-t)| ≤ 6400000 ∧
    good (fun i => a*x i+k i*(b*u)) t g B (a^2*S+b) := by
  obtain ⟨y,hy,hdev⟩ := old
  let z := scale a x-t
  let m := dot k z
  have prev : DeltaEnergy.sq (scale a y) ≤ (4097*g)^2*(a^2*S) := by
    rw [scaled]
    exact (mul_le_mul_of_nonneg_left hy (sq_nonneg a)).trans_eq (by ring)
  have dev := pre x r y t a A B ha hA hB.1 hdev hr ht jump
  refine ⟨target _ _ _ _ _ _ _ hv cap key prev dev hB,
    write (scale a y) k b (b*(u+m)),?_,?_⟩
  · have drive : |u+m| ≤ 4097*g := by
      change |g*v-m-u| ≤ 1/2 at err
      rw [abs_le] at hv err ⊢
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
id: F3299
from: [I0483, F2865, F2867, F2869, F2870, F3297, F3298, E03438]
keywords: [Gated DeltaNet, causal numerator, history induction, bounded query, expired prefix]

Integer numerators for every read on the genuine trajectory fit the
orbit budget, with no prior cap on any innovation or output code.
-/
theorem honest (T : ℕ) (g : ℝ) (x r k q : ℕ → I → ℝ) (a b v A S M : ℕ → ℝ)
    (m l : ℕ → ℤ) (hg : 1 ≤ g) (start : x 0=0) (clean : r 0=0) (init : S 0=0)
    (range : ∀ i ≤ T, 0 ≤ A i ∧ A i ≤ 150000)
    (space : ∀ i ≤ T, g^2*S i ≤ 1048576)
    (law : ∀ i < T, 0 ≤ a i ∧ 0 ≤ b i ∧ b i ≤ 1 ∧ |v i| ≤ 4096 ∧
      DeltaEnergy.sq (k i) ≤ 1 ∧ DeltaEnergy.sq (q i) ≤ 1 ∧
      S (i+1)=a i^2*S i+b i ∧ g^2*(1+a i^2*S i) ≤ 1048576 ∧
      (∃ j ≤ i, ∃ c, |c| * 4800000 ≤ A (i+1) ∧ r (i+1)=scale c (x j)) ∧
      ((r (i+1)=scale (a i) (r i) ∧ a i*A i ≤ A (i+1)) ∨ 2*a i*A i ≤ A (i+1)) ∧
      2147483893 ≤ M i ∧ M i ≤ 2^32 ∧
      x (i+1)=(fun j => a i*x i j+k i j*(b i*unit (M i) (rn (m i)))) ∧
      (m i:ℝ)=M i*(g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) ∧
      (l i:ℝ)=M i*dot (q i) (x (i+1)-r (i+1))) :
    ∀ i < T, |m i| ≤ 6400000*2^32 ∧ |l i| ≤ 6400000*2^32 := by
  have ind (n : ℕ) (hn : n ≤ T) : good (x n) (r n) g (A n) (S n) ∧
      DeltaEnergy.sq (r n) ≤ (A n)^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero =>
        refine ⟨⟨0,?_,?_⟩,?_⟩ <;> simp [DeltaEnergy.sq,start,clean,init,sq_nonneg]
      | succ i =>
        obtain ⟨ha,hb,top,hv,hk,_,hs,cap,⟨j,hj,c,hc,eq⟩,jump,lo,_,hx,hm,_⟩ := law i hn
        obtain ⟨cur,hr⟩ := ih i (by omega) (by omega)
        obtain ⟨old,prior⟩ := ih j (by omega) (by omega)
        have ht : DeltaEnergy.sq (r (i+1)) ≤ (A (i+1))^2 := by
          rw [eq]
          exact deleted _ _ _ hc (close _ _ _ _ _ old (space _ (by omega))
            (range _ (by omega)) prior).1
        refine ⟨?_,ht⟩
        rw [hx,hs]
        exact (step _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i (by omega)).1
          (range _ hn) hr ht jump hb top hv hk cap (error _ _ _ hm lo)).2
  intro i hi
  obtain ⟨ha,hb,top,hv,hk,hq,_,cap,_,jump,lo,up,_,hm,hl⟩ := law i hi
  obtain ⟨cur,hr⟩ := ind i hi.le
  obtain ⟨after,ht⟩ := ind (i+1) hi
  have primary := (step _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i hi.le).1
    (range _ hi) hr ht jump hb top hv hk cap (error _ _ _ hm lo)).1
  have bound := (direction _ _ hq).trans (close _ _ _ _ _ after (space _ hi) (range _ hi) ht).2
  have secondary : |dot (q i) (x (i+1)-r (i+1))| ≤ 6400000 := by
    nlinarith only [bound,sq_abs (dot (q i) (x (i+1)-r (i+1)))]
  have both (j : ℤ) (y : ℝ) (eq : (j:ℝ)=M i*y) (hy : |y| ≤ 6400000) :
      |j| ≤ 6400000*2^32 := by
    have e : |(j:ℝ)| ≤ 6400000*2^32 := by
      rw [eq,abs_mul,abs_of_nonneg (show 0 ≤ M i by linarith),mul_comm]
      exact mul_le_mul hy up (by linarith) (by norm_num)
    exact_mod_cast e
  exact ⟨both _ _ hm primary,both _ _ hl secondary⟩

open OrbitDivisor Finset
/--
id: F3300
from: [I0483, F3258, F3293, F3294, F3299, E03438]
keywords: [weak extraction, first disagreement, interleaved commitments, causal order, Gated DeltaNet]

At each stage the field relation need only specialize to the true
numerator under equality on earlier stages. No condition is put on a
putative integer interpretation of the suffix.
-/
theorem first {d h T : ℕ} (a m t r : ℕ → Fin (n d) → ℤ)
    (v z : ℕ → Lanes (n d) h) (k : ℕ → Fin h)
    (ne : ∀ i < T, a i ≠ 0) (ha : ∀ i < T, ∑ j, |a i j| ≤ 102)
    (hm : ∀ i < T, ∀ j, |m i j| ≤ 6400000*2^32)
    (ht : ∀ i < T, ∀ j, |t i j| ≤ 255)
    (hr : ∀ i < T, ∀ j, SharedDivisor.low 2147483893 (r i j))
    (hz : ∀ i < T, ∀ j, |z i (k i) j| ≤ 1108343775)
    (weak : ∀ i < T, embedded P h (a i) * WeakDivision.image P (interleave (v i)) =
        WeakDivision.image P (interleave (z i)))
    (scale : ∀ i < T, (∀ s < i, ∀ j,
        ((v s (k s) j+65536*t s j:ℤ):ZMod P) = (rn (m s j):ZMod P)) →
      ∀ j, ((m i j+1073741946-r i j-2147483893*65536*t i j : ℤ):ZMod P) =
        (Q:ZMod P)*(v i (k i) j:ZMod P)) :
    ∀ i < T, ∀ j, ((v i (k i) j+65536*t i j:ℤ):ZMod P) = (rn (m i j):ZMod P) := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    intro hi j
    have eq := scale i hi fun s hs => ih s hs (by omega)
    have dv := row d (a i) (m i) (t i) (r i) (v i) (z i) (k i)
      (ne i hi) (ha i hi) (hm i hi) (ht i hi) (hr i hi) (hz i hi) (weak i hi) eq
    exact (recover _ _ _ _ (hm i hi j) (hr i hi j) (dv j) (eq j)).1

end
end Akita.ScaledWindow
