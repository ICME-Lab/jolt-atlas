import Akita.PlainGains

/-! I0429. Use the full RMS energy once, then bound the discrete search
for an optimum of the resulting joint envelope. -/
namespace Akita.HeadEnvelope
open Finset Readback DeltaEnergy
noncomputable section
variable {I : Type*} [Fintype I]

/--
id: F2924
from: [I0429, F2863, F2880, F2882, F2914]
keywords: [partial head, scaled RMSNorm, unrotated channels, energy budget]

The entire unrotated subvector fits in the same unit ball after
multiplication by 1023, even when the denominator uses other channels. -/
theorem ball (x : I → ℝ) (S r D : ℝ) (energy : DeltaEnergy.sq x ≤ S)
    (root : 16*S+4295 < (r+1)^2) (pos : 0 < r) (den : 256*r ≤ D) :
    DeltaEnergy.sq (scale (1023/D) x) ≤ 1 := by
  have hD : 0 < D := by linarith
  have e := HeadBudget.root 16 S r root
  have g : 1023^2 * DeltaEnergy.sq x ≤ D^2 := by
    have t := pow_le_pow_left₀ (show 0 ≤ 256*r by positivity) den 2
    linarith [sq_nonneg r]
  rw [WindowEnvelope.scaled,div_pow,div_mul_eq_mul_div,div_le_iff₀ (by positivity : 0 < D^2)]
  linarith

/--
id: F2925
from: [I0429, F2885]
keywords: [diagonal defect, Euclidean ball, maximum product error]

The maximum diagonal coefficient error bounds the entire
unrounded bilinear error on two unit balls. -/
theorem diagonal (x y e : I → ℝ) (t : ℝ) (ht : 0 ≤ t)
    (hx : DeltaEnergy.sq x ≤ 1) (hy : DeltaEnergy.sq y ≤ 1) (he : ∀ i, |e i| ≤ t) :
    |∑ i, e i * x i * y i| ≤ t := by
  have h : DeltaEnergy.sq (fun i => e i*x i) ≤ t^2 := by
    calc
      _ ≤ ∑ i, t^2*(x i)^2 := by
        refine sum_le_sum fun i _ => ?_
        rw [mul_pow]
        have r := pow_le_pow_left₀ (abs_nonneg _) (he i) 2
        rw [sq_abs] at r
        exact mul_le_mul_of_nonneg_right r (sq_nonneg _)
      _ = t^2 * DeltaEnergy.sq x := by rw [DeltaEnergy.sq,mul_sum]
      _ ≤ _ := by simpa using mul_le_mul_of_nonneg_left hx (sq_nonneg t)
  simpa only [dot,mul_one] using HeadBudget.score (fun i => e i*x i) y t 1
    ht zero_le_one h (by simpa using hy)

/--
id: F2926
from: [I0429, F1114, F2915]
keywords: [linear perturbation, RMS energy, rounding, joint coefficient norm]

The two linear terms cost at most the root of half the
combined coefficient energy. -/
theorem linear (x y p q a b : I → ℝ) (L : ℝ) (hl : 0 ≤ L)
    (hx : DeltaEnergy.sq x ≤ 1) (hy : DeltaEnergy.sq y ≤ 1) (energy : DeltaEnergy.sq p + DeltaEnergy.sq q ≤ 2*L^2)
    (ha : ∀ i, |a i| ≤ 1/2) (hb : ∀ i, |b i| ≤ 1/2) :
    |∑ i, (p i*x i*b i + q i*y i*a i)| ≤ L := by
  have one (u v w : I → ℝ) (h : DeltaEnergy.sq v ≤ 1) (hw : ∀ i, |w i| ≤ 1/2) :
      (∑ i, u i*v i*w i)^2 ≤ DeltaEnergy.sq u / 4 := by
    have bound : DeltaEnergy.sq (fun i => v i*w i) ≤ 1/4 := by
      apply le_trans (b:=∑ i, (v i)^2*(1/2:ℝ)^2)
      · refine sum_le_sum fun i _ => ?_
        rw [mul_pow]
        have h1 := pow_le_pow_left₀ (abs_nonneg _) (hw i) 2
        rw [sq_abs] at h1
        exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
      · rw [← sum_mul]
        unfold DeltaEnergy.sq at h
        linarith
    have hu : 0 ≤ DeltaEnergy.sq u := sum_nonneg fun _ _ => sq_nonneg _
    have cs : (∑ i, u i * (v i * w i))^2 ≤ DeltaEnergy.sq u * DeltaEnergy.sq (fun i => v i*w i) :=
      sum_mul_sq_le_sq_mul_sq univ u (fun i => v i*w i)
    simp only [mul_assoc]
    exact cs.trans ((mul_le_mul_of_nonneg_left bound hu).trans_eq (by ring))
  rw [sum_add_distrib]
  have l := one p x b hx hb
  have r := one q y a hy ha
  generalize (∑ i, p i*x i*b i) = u at *
  generalize (∑ i, q i*y i*a i) = v at *
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (u-v)]

/--
id: F2927
from: [I0429, F2915, F2925, F2926]
keywords: [head envelope, integer dot product, shared rounding budget]

Use x and y in scaled input units. A nearest output round then
contributes h times an error of magnitude at most one half. -/
theorem envelope (x y p q a b P : I → ℝ) (h t L : ℝ)
    (ht : 0 ≤ t) (hl : 0 ≤ L) (hh : 0 ≤ h)
    (hx : DeltaEnergy.sq x ≤ 1) (hy : DeltaEnergy.sq y ≤ 1) (energy : DeltaEnergy.sq p + DeltaEnergy.sq q ≤ 2*L^2)
    (he : ∀ i, |p i*q i-P i| ≤ t)
    (ha : ∀ i, |a i| ≤ 1/2) (hb : ∀ i, |b i| ≤ 1/2) :
    |∑ i, ((p i*x i+h*a i)*(q i*y i+h*b i)-P i*x i*y i)| ≤
      t+h*L+(Fintype.card I:ℝ)*h^2/4 := by
  let e := ∑ i, (p i*q i-P i)*x i*y i
  let u := ∑ i, (p i*x i*b i + q i*y i*a i)
  let v := ∑ i, a i*b i
  have err : |e| ≤ t := diagonal x y (fun i => p i*q i-P i) t ht hx hy he
  have lin : |u| ≤ L := linear x y p q a b L hl hx hy energy ha hb
  have cross : |v| ≤ (Fintype.card I:ℝ)/4 := by
    apply le_trans (abs_sum_le_sum_abs _ _)
    apply le_trans (b:=∑ _ : I, (1/2:ℝ)*(1/2))
    · refine sum_le_sum fun i _ => ?_
      rw [abs_mul]
      exact mul_le_mul (ha i) (hb i) (abs_nonneg _) (by norm_num)
    · rw [sum_const,nsmul_eq_mul,card_univ]
      linarith
  have eq : (∑ i, ((p i*x i+h*a i)*(q i*y i+h*b i)-P i*x i*y i)) =
      (e+h*u) + h^2*v := by
    simp only [e,u,v,mul_sum,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    ring
  rw [eq]
  have m := (abs_add_le (e+h*u) (h^2*v)).trans (add_le_add_left (abs_add_le e (h*u)) _)
  rw [abs_mul h u,abs_mul (h^2),abs_of_nonneg hh,abs_of_nonneg (sq_nonneg h)] at m
  linarith only [m,err,mul_le_mul_of_nonneg_left lin hh,
    mul_le_mul_of_nonneg_left cross (sq_nonneg h)]

/--
id: F2928
from: [I0429, F2927]
keywords: [gain imbalance, coefficient energy, per-coordinate bound, branch and bound]

The entire remaining energy bounds one squared imbalance.
The coefficient magnitudes need no lower bound. -/
theorem budget (p q P : I → ℝ) (t : ℝ) (he : ∀ i, |p i*q i-P i| ≤ t) :
    (∑ i, P i) - Fintype.card I*t ≤ (DeltaEnergy.sq p+DeltaEnergy.sq q)/2 ∧
    ∀ j, (p j-q j)^2 ≤ DeltaEnergy.sq p+DeltaEnergy.sq q-2*((∑ i, P i)-Fintype.card I*t) := by
  have e : (∑ i, (p i-q i)^2) ≤ DeltaEnergy.sq p+DeltaEnergy.sq q-2*((∑ i, P i)-Fintype.card I*t) := by
    have k : (Fintype.card I:ℝ)*t = ∑ _ : I, t := by rw [sum_const,nsmul_eq_mul,card_univ]
    rw [k,DeltaEnergy.sq,DeltaEnergy.sq,← sum_add_distrib,← sum_sub_distrib,mul_sum,← sum_sub_distrib]
    refine sum_le_sum fun i _ => ?_
    linarith only [(abs_le.mp (he i)).1]
  refine ⟨?_,fun j => le_trans (single_le_sum (fun i _ => sq_nonneg (p i-q i)) (mem_univ j)) e⟩
  have pos : 0 ≤ ∑ i, (p i-q i)^2 := sum_nonneg fun _ _ => sq_nonneg _
  linarith

/--
id: F2929
from: [I0429, F2928]
keywords: [incumbent bound, maximum error, root lower estimate, finite search]

A competitive envelope imposes a product tolerance before
any coefficient pairs are enumerated. -/
theorem tolerance (s t h d L U : ℝ) (hs : 0 < s) (hl : 0 ≤ L) (ht : 0 ≤ t)
    (hh : 0 ≤ h) (hd : 0 ≤ d) (lower : s^2-d*t ≤ L^2)
    (inc : t+h*L ≤ U) : (s-h*d)*t ≤ (U-h*s)*s := by
  have b : s*(s-L) ≤ d*t := by
    rcases le_total s L with small|large
    · exact (mul_nonpos_of_nonneg_of_nonpos hs.le (sub_nonpos.mpr small)).trans
        (mul_nonneg hd ht)
    nlinarith [mul_nonneg hl (sub_nonneg.mpr large)]
  linarith only [mul_le_mul_of_nonneg_left inc hs.le,mul_le_mul_of_nonneg_left b hh]

/--
id: F2930
from: [I0429, F2928, F2929]
keywords: [branch and bound, diagonal error, imbalance, head-wide search]

The same product tolerance bounds all coefficient differences of a
potential winner. The search can use a common integral upper bound. -/
theorem band (p q P : I → ℝ) (s t h L U T : ℝ)
    (hs : 0 < s) (hl : 0 ≤ L) (ht : 0 ≤ t) (hh : 0 < h)
    (he : ∀ i, |p i*q i-P i| ≤ t) (energy : DeltaEnergy.sq p+DeltaEnergy.sq q ≤ 2*L^2)
    (sumP : s^2 ≤ ∑ i, P i) (inc : t+h*L ≤ U)
    (slope : h*(Fintype.card I:ℝ) < s)
    (top : (U-h*s)*s ≤ (s-h*Fintype.card I)*T) :
    t ≤ T ∧ ∀ j, (p j-q j)^2 ≤ 2*((U/h)^2-s^2+Fintype.card I*T) := by
  have pos : (0:ℝ) ≤ Fintype.card I := by positivity
  have b := budget p q P t he
  have k := tolerance s t h (Fintype.card I) L U hs hl ht hh.le pos (by linarith [b.1]) inc
  have tt := (mul_le_mul_iff_right₀ (sub_pos.mpr slope)).mp (k.trans top)
  refine ⟨tt,fun j => ?_⟩
  have le : L ≤ U/h := (le_div_iff₀ hh).mpr (by nlinarith)
  linarith only [b.2 j,energy,sumP,pow_le_pow_left₀ hl le 2,mul_le_mul_of_nonneg_left tt pos]

/--
id: F2931
from: [I0429, F2927]
keywords: [product tolerance sweep, Pareto frontier, finite grid optimum]

At each distinct error threshold use the least energy per coordinate.
Taking the best such threshold suffices for the joint objective. -/
theorem front (A B : I → ℝ) (s t L M h : ℝ) (st : s ≤ t)
    (hm : 0 ≤ M) (hh : 0 ≤ h)
    (la : ∑ i, A i = 2*L^2) (mb : ∑ i, B i = 2*M^2)
    (best : ∀ i, A i ≤ B i) : s+h*L ≤ t+h*M := by
  have e : ∑ i, A i ≤ ∑ i, B i := sum_le_sum fun i _ => best i
  have g : L ≤ M := by nlinarith
  exact add_le_add st (mul_le_mul_of_nonneg_left g hh)

end
end Akita.HeadEnvelope
