import Akita.RadiusPivot
import Akita.WindowEnvelope

/-! I0450. Scale the analysis of a single column without changing the
rounded innovation. Allocate square budgets across the value channels. -/
namespace Akita.RadiusEnvelope
open Finset Readback DeltaEnergy DeltaLift WindowEnvelope
noncomputable section
variable {K : Type*} [Fintype K]

/--
id: F3067
from: [I0450, F2863, F2867, E03180, E03181]
keywords: [window proof, rescaling, norm budget, per-channel]

Scaling the comparison state and both prefix states by the same real
constant reuses the old closure theorem at a smaller squared budget. -/
theorem narrow (x r : K → ℝ) (g A S c : ℝ) (cp : 0 < c)
    (h : good x r g (c*A) S) (space : g^2*S ≤ c^2*1048576)
    (lim : 0 ≤ A ∧ A ≤ 150000) (tail : DeltaEnergy.sq r ≤ (c*A)^2) :
    DeltaEnergy.sq x ≤ (c*4800000)^2 ∧ DeltaEnergy.sq (x-r) ≤ (c*4800000)^2 := by
  have norm (u : K → ℝ) : DeltaEnergy.sq (scale c⁻¹ u) = DeltaEnergy.sq u/c^2 := by
    rw [scaled,inv_pow,div_eq_mul_inv,mul_comm]
  have sub (u v : K → ℝ) : scale c⁻¹ u - scale c⁻¹ v = scale c⁻¹ (u-v) := by
    funext i
    simp [scale,mul_sub]
  obtain ⟨y,hy,err⟩ := h
  have h' : good (scale c⁻¹ x) (scale c⁻¹ r) (g/c) A S := by
    refine ⟨scale c⁻¹ y,?_,?_⟩
    · rw [norm,div_le_iff₀ (by positivity)]
      exact hy.trans_eq (by field_simp)
    · rw [sub,sub,norm,div_le_iff₀ (by positivity)]
      exact err.trans_eq (by ring)
  have s : (g/c)^2*S ≤ 1048576 := by
    rw [div_pow,div_mul_eq_mul_div,div_le_iff₀ (by positivity),mul_comm (1048576:ℝ)]
    exact space
  have t : DeltaEnergy.sq (scale c⁻¹ r) ≤ A^2 := by
    rw [norm,div_le_iff₀ (by positivity)]
    exact tail.trans_eq (by ring)
  have both := close _ _ _ _ _ h' s lim t
  rw [sub,norm,norm,div_le_iff₀ (by positivity),div_le_iff₀ (by positivity)] at both
  rw [mul_pow,mul_comm (c^2)]
  exact both

/--
id: F3068
from: [I0450, F2863, F2865, F2868, F2869, F2870, F3067, E03180, E03181, E03182]
keywords: [Gated DeltaNet, raw directional read, moving window, causal induction, discount]

Apply the original checked integer lift with an arbitrary positive
share c². No division of an observable, innovation or key is needed. -/
theorem column (T : ℕ) (g c : ℝ) (x r k q : ℕ → K → ℝ) (a b v A S : ℕ → ℝ)
    (u : ℕ → ℤ) (hg : 1 ≤ g) (cp : 0 < c) (ct : c ≤ 1)
    (start : x 0=0) (clean : r 0=0) (init : S 0=0)
    (range : ∀ i ≤ T, 0 ≤ A i ∧ A i ≤ 150000)
    (space : ∀ i ≤ T, g^2*S i ≤ c^2*1048576)
    (step : ∀ i < T, 0 ≤ a i ∧ 0 ≤ b i ∧ b i ≤ 1 ∧ |v i| ≤ 4096 ∧
      DeltaEnergy.sq (k i) ≤ 1 ∧ DeltaEnergy.sq (q i) ≤ 1 ∧
      S (i+1)=a i^2*S i+b i ∧ g^2*(1+a i^2*S i) ≤ 1048576 ∧
      (∃ j ≤ i, ∃ d, |d| * 4800000 ≤ A (i+1) ∧ r (i+1)=scale d (x j)) ∧
      ((r (i+1)=scale (a i) (r i) ∧ a i*A i ≤ A (i+1)) ∨ 2*a i*A i ≤ A (i+1)) ∧
      x (i+1)=(fun j => a i*x i j+k i j*(b i*u i)) ∧
      checked (g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) (u i)) :
    ∀ i < T, nearest (g*v i-dot (k i) (scale (a i) (x i)-r (i+1))) (u i) ∧
      (dot (q i) (x (i+1)-r (i+1)))^2 ≤ c^2*4800000^2 := by
  have smaller (i : ℕ) (hi : i ≤ T) : 0 ≤ c*A i ∧ c*A i ≤ 150000 :=
    ⟨mul_nonneg cp.le (range _ hi).1,
      (mul_le_of_le_one_left (range _ hi).1 ct).trans (range _ hi).2⟩
  have refineJump (i : ℕ) (hi : i < T) :
      ((r (i+1)=scale (a i) (r i) ∧ a i*(c*A i) ≤ c*A (i+1)) ∨
        2*a i*(c*A i) ≤ c*A (i+1)) := by
    obtain ⟨_,_,_,_,_,_,_,_,_,⟨e,h⟩|h,_,_⟩ := step i hi
    · exact Or.inl ⟨e,by rw [mul_left_comm]; exact mul_le_mul_of_nonneg_left h cp.le⟩
    · exact Or.inr (by rw [mul_left_comm]; exact mul_le_mul_of_nonneg_left h cp.le)
  have ind (n : ℕ) (hn : n ≤ T) : good (x n) (r n) g (c*A n) (S n) ∧
      DeltaEnergy.sq (r n) ≤ (c*A n)^2 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      cases n with
      | zero =>
        refine ⟨⟨0,?_,?_⟩,?_⟩ <;> simp [DeltaEnergy.sq,start,clean,init,sq_nonneg]
      | succ i =>
        obtain ⟨ha,hb,top,hv,hk,_,hs,cap,⟨j,hj,d,hd,eq⟩,_,hx,m⟩ := step i hn
        obtain ⟨cur,hr⟩ := ih i (by omega) (by omega)
        obtain ⟨old,prior⟩ := ih j (by omega) (by omega)
        have ht : DeltaEnergy.sq (r (i+1)) ≤ (c*A (i+1))^2 := by
          have bound := (narrow _ _ _ _ _ _ cp old (space _ (by omega))
            (range _ (by omega)) prior).1
          rw [eq,scaled]
          have w : |d| * (c*4800000) ≤ c*A (i+1) := by
            rw [mul_left_comm]
            exact mul_le_mul_of_nonneg_left hd cp.le
          have w2 := pow_le_pow_left₀ (by positivity) w 2
          rw [mul_pow,sq_abs] at w2
          exact (mul_le_mul_of_nonneg_left bound (sq_nonneg d)).trans w2
        refine ⟨?_,ht⟩
        rw [hx,hs]
        exact (WindowEnvelope.update _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha
          (smaller _ (by omega)).1 (smaller _ hn) hr ht (refineJump _ hn) hb top hv hk cap m).2
  intro i hi
  obtain ⟨ha,hb,top,hv,hk,hq,_,cap,_,_,_,m⟩ := step i hi
  obtain ⟨cur,hr⟩ := ind i hi.le
  obtain ⟨after,ht⟩ := ind (i+1) hi
  refine ⟨(WindowEnvelope.update _ _ _ _ _ _ _ _ _ _ _ _ cur hg ha
    (smaller _ hi.le).1 (smaller _ hi) hr ht (refineJump _ hi) hb top hv hk cap m).1,?_⟩
  rw [← mul_pow]
  exact (WindowEnvelope.direction _ _ hq).trans
    (narrow _ _ _ _ _ _ cp after (space _ hi) (range _ hi) ht).2

/--
id: F3069
from: [I0450, F2791, F3068, E03181, E03182]
keywords: [context length, rescaled gain, cumulative weight]

The product bound on a horizon and the squared gain suffices for
both the reduced live budget and the original causal lift. -/
theorem length (S a b : ℕ → ℝ) (g c : ℝ) (T : ℕ) (init : S 0=0)
    (cp : 0 < c) (ct : c ≤ 1) (cap : g^2*T ≤ c^2*1048576)
    (ok : ∀ t < T, |a t| ≤ 1 ∧ 0 ≤ b t ∧ b t ≤ 1 ∧ S (t+1)=a t^2*S t+b t) :
    (∀ t ≤ T, g^2*S t ≤ c^2*1048576) ∧ ∀ t < T, g^2*(1+a t^2*S t) ≤ 1048576 := by
  have rewriteCap (x : ℝ) : (g/c)^2*x ≤ 1048576 ↔ g^2*x ≤ c^2*1048576 := by
    rw [div_pow,div_mul_eq_mul_div,div_le_iff₀ (by positivity),mul_comm (1048576:ℝ)]
  have l := DeltaInnovation.length _ _ _ _ _ init ((rewriteCap _).mpr cap) ok
  refine ⟨fun t ht => (rewriteCap _).mp (l.1 t ht).2,fun t ht => ?_⟩
  exact ((rewriteCap _).mp (l.2 t ht)).trans
    (mul_le_of_le_one_left (by norm_num) (by nlinarith))

/--
id: F3070
from: [I0450, F3068, E03182]
keywords: [gain transfer, value box, innovation, fixed point]

A real gain used in the proof can differ from the physical one while
preserving the exact target at every step. -/
theorem transfer (g v h m : ℝ) (hp : 1 ≤ h) (cap : |g*v| ≤ h*4096) :
    |g*v/h| ≤ 4096 ∧ h*(g*v/h)-m = g*v-m := by
  have pos : 0 < h := by linarith
  rw [abs_div,abs_of_pos pos,div_le_iff₀ pos,mul_comm (4096:ℝ)]
  exact ⟨cap,by field_simp⟩

abbrev V := RadiusCrossing.I
def realCols := univ.erase (128:V)

/--
id: F3071
from: [I0450, F3069, F3070, E03181, E03182]
keywords: [proportional allocation, squared shares, gain budget]

The proportional allocation is feasible whenever the product of
the discounted horizon and the sum of squared gains fits. -/
theorem shares (h : V → ℝ) (S : ℝ) (pos : ∀ j ∈ realCols, 1 ≤ h j)
    (cap : S * ∑ j ∈ realCols, (h j)^2 ≤ 1048576) :
    ∃ c : V → ℝ, (∑ j ∈ realCols, (c j)^2) ≤ 1 ∧
      ∀ j ∈ realCols, 0 < c j ∧ c j ≤ 1 ∧ (h j)^2*S ≤ (c j)^2*1048576 := by
  let H := ∑ j ∈ realCols, (h j)^2
  have lim (j : V) (hj : j ∈ realCols) : (h j)^2 ≤ H :=
    single_le_sum (f:=fun i => (h i)^2) (fun _ _ => sq_nonneg _) hj
  have hp : 0 < H := by
    have z : (0:V) ∈ realCols := mem_erase.mpr ⟨by decide,mem_univ _⟩
    nlinarith only [lim 0 z,pos 0 z]
  have sp := Real.sqrt_pos.mpr hp
  have sum : (∑ j ∈ realCols, (h j/Real.sqrt H)^2) = 1 := by
    simp_rw [div_pow,Real.sq_sqrt hp.le]
    rw [← sum_div]
    exact div_self hp.ne'
  refine ⟨fun j => h j/Real.sqrt H,sum.le,fun j hj => ?_⟩
  have pj : 0 < h j := lt_of_lt_of_le (by norm_num) (pos j hj)
  refine ⟨by positivity,(div_le_iff₀ sp).mpr ?_,?_⟩
  · rw [one_mul]
    nlinarith only [lim j hj,sp,Real.sq_sqrt hp.le]
  · rw [div_pow,Real.sq_sqrt hp.le,div_mul_eq_mul_div,le_div_iff₀ hp]
    change S*H ≤ _ at cap
    exact le_trans (by ring_nf; exact le_rfl) (mul_le_mul_of_nonneg_left cap (sq_nonneg (h j)))

/--
id: F3072
from: [I0450, F3047, F3068, F3071, E03157, E03181]
keywords: [joint energy, raw numerator, row read, value channels]

Sum the 128 raw integer read bounds at a common clock divisor. -/
theorem combine (x : V → ℤ) (c : V → ℝ) (D : ℤ) (hp : 2^39 ≤ D) (hd : D ≤ 2^40)
    (mass : (∑ j ∈ realCols, (c j)^2) ≤ 1)
    (read : ∀ j ∈ realCols, ((x j:ℝ)/D)^2 ≤ (c j)^2*4800000^2) :
    (∑ j ∈ realCols, (x j)^2) ≤ (4800000*2^40)^2 := by
  have d : (0:ℝ) < D := by exact_mod_cast (show 0 < D by omega)
  have hi : (D:ℝ) ≤ 2^40 := by exact_mod_cast hd
  have a := sum_le_sum read
  simp_rw [div_pow] at a
  rw [← sum_div,← sum_mul,div_le_iff₀ (by positivity)] at a
  have b : (∑ j ∈ realCols, (x j:ℝ)^2) ≤ (4800000*2^40)^2 := by
    rw [mul_pow]
    exact a.trans (mul_le_mul (mul_le_of_le_one_left (by norm_num) mass)
      (pow_le_pow_left₀ d.le hi _) (sq_nonneg _) (by norm_num))
  exact_mod_cast b

/--
id: F3073
from: [I0450, F3047, F3065, F3072, E03180, E03181]
keywords: [joint read, radius pivot, stabilizer, canonical output]

Eligible column shares imply existence and uniqueness of the reduced
integer direction, including the stabilizer as the final coordinate. -/
theorem row (x : V → ℤ) (c : V → ℝ) (D G : ℤ) (hd : 2^39 ≤ D ∧ D ≤ 2^40)
    (div : 2^22 ∣ D) (hg : 512 ≤ G ∧ G ≤ 2^20)
    (he : x 128 = D*G*536871/2^22)
    (mass : (∑ j ∈ realCols, (c j)^2) ≤ 1)
    (read : ∀ j ∈ realCols, ((x j:ℝ)/D)^2 ≤ (c j)^2*4800000^2) :
    ∃ t, RadiusCrossing.pass x t ∧
      ∀ z, (∃ s, RadiusPivot.test x z s) ↔ z = RadiusCrossing.code x t := by
  obtain ⟨_,eps,cap⟩ := RadiusDigits.pad x D G hd div hg
    (combine _ _ _ hd.1 hd.2 mass read) he
  exact RadiusPivot.unique x cap eps

end
end Akita.RadiusEnvelope
