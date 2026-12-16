import Akita.ScaledWindow
import Akita.CoupledRounding

/-! I0510. Move the write gate into the key and the drive. -/
namespace Akita.SplitGate
open Readback DeltaEnergy WindowEnvelope CoupledRounding Finset
noncomputable section
variable {I : Type*} [Fintype I]

/--
id: F3436
from: [I0510, F2656, F2673, F2789, E03593]
keywords: [Gated DeltaNet, square root, gate absorption, rank one, write]

The exact real factorization requires both changes. The read query stays fixed.
-/
theorem absorb (x k : I → ℝ) (v c b : ℝ) (eq : c^2=b) :
    write x (scale c k) 1 (c*v) = write x k b (b*v) := by
  have h : dot (scale c k) x = c*dot k x := by
    simp only [dot,scale,mul_sum,mul_assoc]
  funext i
  unfold write
  rw [h,← eq]
  unfold scale
  ring

/--
id: F3437
from: [I0510, F3013, F3015, F3296, F3297, E03593, E03595]
keywords: [coupled rounding, recurrent read, mantissa, interpreted innovation]

The lower endpoint of the mantissa grid absorbs the error beyond a half tie.
-/
theorem unitError (m o x y : ℤ) (v M : ℝ)
    (hx : box 65536 x) (hy : box 65536 y)
    (eq : m+8421248=256*65536*o+x+256*y) (rep : (m:ℝ)=M*v)
    (lo : 16842752 ≤ M) :
    |v-16777216*o/M| ≤ 1/2 := by
  have b : |m-256*65536*o| ≤ 8421248 :=
    (CoupledRounding.error hx hy (by decide : (0:ℤ)<256) (by decide) eq).1
  have t : |(m:ℝ)-256*65536*o| ≤ 8421248 := by exact_mod_cast b
  have hp : 0 < M := by linarith
  rw [rep,abs_le] at t
  rw [abs_le]
  constructor
  · rw [le_sub_comm,div_le_iff₀ hp]
    linarith
  · rw [sub_le_comm,le_div_iff₀ hp]
    linarith

/--
id: F3438
from: [I0510, F2865, F2867, F2869, F2870, F3298, F3299, F3437, E03593, E03595]
keywords: [window exposure, integer numerator, coupled innovation, deletion, value bound]

An innovation certified within a half in interpreted units need not
be a scalar nearest rounding. Neighbouring channels may determine its error.
-/
theorem trajectory (T : ℕ) (g : ℝ) (x r k q : ℕ → I → ℝ) (a b v A S M u : ℕ → ℝ)
    (m l : ℕ → ℤ) (hg : 1 ≤ g) (start : x 0=0) (clean : r 0=0) (init : S 0=0)
    (range : ∀ i ≤ T, 0 ≤ A i ∧ A i ≤ 150000)
    (space : ∀ i ≤ T, g^2*S i ≤ 1048576)
    (law : ∀ i < T, 0 ≤ a i ∧ 0 ≤ b i ∧ b i ≤ 1 ∧ |v i| ≤ 4096 ∧
      DeltaEnergy.sq (k i) ≤ 1 ∧ DeltaEnergy.sq (q i) ≤ 1 ∧
      S (i+1)=a i^2*S i+b i ∧ g^2*(1+a i^2*S i) ≤ 1048576 ∧
      (∃ j ≤ i, ∃ c, |c| * 4800000 ≤ A (i+1) ∧ r (i+1)=scale c (x j)) ∧
      ((r (i+1)=scale (a i) (r i) ∧ a i*A i ≤ A (i+1)) ∨ 2*a i*A i ≤ A (i+1)) ∧
      0 < M i ∧ M i ≤ 2^25 ∧
      x (i+1)=(fun j => a i*x i j+k i j*(b i*u i)) ∧
      |g*v i-dot (k i) (scale (a i) (x i)-r (i+1))-u i| ≤ 1/2 ∧
      (m i:ℝ)=M i*(g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) ∧
      (l i:ℝ)=M i*dot (q i) (x (i+1)-r (i+1))) :
    ∀ i < T, |m i| ≤ 6400000*2^25 ∧ |l i| ≤ 6400000*2^25 := by
  have ind (n : ℕ) (hn : n ≤ T) : good (x n) (r n) g (A n) (S n) ∧
      DeltaEnergy.sq (r n) ≤ (A n)^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero =>
        refine ⟨⟨0,?_,?_⟩,?_⟩ <;> simp [DeltaEnergy.sq,start,clean,init,sq_nonneg]
      | succ i =>
        obtain ⟨ha,hb,top,hv,hk,_,hs,cap,⟨j,hj,c,hc,eq⟩,jump,_,_,hx,err,_⟩ := law i hn
        obtain ⟨cur,hr⟩ := ih i (by omega) (by omega)
        obtain ⟨old,prior⟩ := ih j (by omega) (by omega)
        have ht : DeltaEnergy.sq (r (i+1)) ≤ (A (i+1))^2 := by
          rw [eq]
          exact deleted _ _ _ hc (close _ _ _ _ _ old (space _ (by omega))
            (range _ (by omega)) prior).1
        refine ⟨?_,ht⟩
        rw [hx,hs]
        exact (ScaledWindow.step _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i (by omega)).1
          (range _ hn) hr ht jump hb top hv hk cap err).2
  intro i hi
  obtain ⟨ha,hb,top,hv,hk,hq,_,cap,_,jump,lo,up,_,err,hm,hl⟩ := law i hi
  obtain ⟨cur,hr⟩ := ind i hi.le
  obtain ⟨after,ht⟩ := ind (i+1) hi
  have primary := (ScaledWindow.step _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha (range i hi.le).1
    (range _ hi) hr ht jump hb top hv hk cap err).1
  have bound := (direction _ _ hq).trans (close _ _ _ _ _ after (space _ hi) (range _ hi) ht).2
  have secondary : |dot (q i) (x (i+1)-r (i+1))| ≤ 6400000 := by
    nlinarith only [bound,sq_abs (dot (q i) (x (i+1)-r (i+1)))]
  have both (j : ℤ) (y : ℝ) (eq : (j:ℝ)=M i*y) (hy : |y| ≤ 6400000) :
      |j| ≤ 6400000*2^25 := by
    have e : |(j:ℝ)| ≤ 6400000*2^25 := by
      rw [eq,abs_mul,abs_of_nonneg (show 0 ≤ M i by linarith),mul_comm]
      exact mul_le_mul hy up (by linarith) (by norm_num)
    exact_mod_cast e
  exact ⟨both _ _ hm primary,both _ _ hl secondary⟩

/--
id: F3439
from: [I0510, F2673, F2863, F3298, F3436, F3438, E03593]
keywords: [scaled key, gate norm, signed drive, comparison hypothesis]

Supplying a scaled value and a contractive quantized key permits unit
write weight in the energy induction.
-/
theorem inputs (v c : ℝ) (k : I → ℝ) (hv : |v|≤4096) (hc : |c|≤1)
    (hk : DeltaEnergy.sq k ≤ 1) :
    |c*v| ≤ 4096 ∧ DeltaEnergy.sq (scale c k) ≤ 1 := by
  rw [abs_mul,scaled]
  have h := pow_le_pow_left₀ (abs_nonneg _) hc 2
  rw [sq_abs] at h
  exact ⟨(mul_le_mul hc hv (abs_nonneg _) (by norm_num)).trans (by norm_num),
    (mul_le_of_le_one_right (sq_nonneg c) hk).trans (by linarith)⟩

end
end Akita.SplitGate
