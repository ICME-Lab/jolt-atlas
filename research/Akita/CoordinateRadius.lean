import Akita.FactorDirection

/-! I0553. Test a coordinate using a different trial direction. -/
namespace Akita.CoordinateRadius
open Finset DiscreteRadius LowEnergy Residue

/--
id: F3726
from: [I0553, F3499, F3500, E03887]
keywords: [one-hot direction, upper score, coordinate support, integer input]

The genuine maximizing score also bounds both signs of every
coordinate trial. Use the zero-scale moment identity for the dot.
-/
theorem trial (x : Row) (E R d u : ℤ) (hd : 0<d) (i : Fin 1024)
    (pass : level x E R d ≤ 0) :
    2*d*(u*x i)-d^2*(u^2+R^2)+E ≤ 0 := by
  let h : Row := fun j => if j=i then u else 0
  have v := (largest x h E R d hd).trans pass
  rw [moments x h E R d 0] at v
  have hh : energy h = u^2 := by simp [energy,h,ite_pow]
  have hx : dot h (error x h 0) = u*x i := by simp [dot,error,h,ite_mul]
  simpa only [hh,hx,zero_mul,zero_add] using v

/--
id: F3727
from: [I0553, F3039, F3726, E03885, E03887]
keywords: [signed rounding, coordinate cap, normalized direction, stabilized radius]

The maximum coordinate does not need an additive rounding margin.
-/
theorem cap (x : Row) (E R d : ℤ) (hd : 0<d) (hr : 0<R) (he : 0≤E)
    (pass : level x E R d ≤ 0) (i : Fin 1024) :
    |x i|≤d*R ∧ |code x d i|≤R := by
  have hi := trial x E R d R hd i pass
  have lo := trial x E R d (-R) hd i pass
  have pos : 0<2*d*R := by positivity
  have h : |x i|≤d*R := by
    rw [abs_le]
    constructor <;> apply le_of_mul_le_mul_left _ pos
    · linarith only [lo,he]
    · linarith only [hi,he]
  refine ⟨h,?_⟩
  obtain ⟨l,r⟩ := abs_le.mp h
  have e := (RadiusCrossing.nearest (x i) d _ hd).mp rfl
  unfold code
  rw [abs_le]
  constructor
  · by_contra! bad
    have m := mul_le_mul_of_nonneg_left (show RadiusCrossing.rn (x i) d ≤ -R-1 by omega) hd.le
    linarith only [e.2,l,m,hd]
  · by_contra! bad
    have m := mul_le_mul_of_nonneg_left (show R+1 ≤ RadiusCrossing.rn (x i) d by omega) hd.le
    linarith only [e.1,r,m,hd]

/--
id: F3728
from: [I0553, F3505, E03884, E03887]
keywords: [prior prefix, Euclidean radius, integer ceiling, discrete score]

The previous input itself has a norm bound with just one unit of slack.
-/
theorem prior (x : Row) (E R a d : ℤ) (hd : 0<d) (hr : 128≤R)
    (he : 0≤E) (h : test x E R a d) : energy x ≤ (d*(R+1))^2 := by
  have l : R^2+256 ≤ (R+1)^2 := by linarith
  rw [mul_pow]
  exact (le_trans ((le_add_of_nonneg_right he).trans (bracket x E R a d hd h).2)
    (mul_le_mul_of_nonneg_left l (sq_nonneg d)))

/--
id: F3729
from: [I0553, F3727, E03885, E03887]
keywords: [signed byte, symmetric alphabet, gain scale, seven bits]

Changing the gain denominator to 243 or 121 avoids a bias.
-/
theorem widths (x : Row) (E d : ℤ) (hd : 0<d) (he : 0≤E)
    (i : Fin 1024) :
    (level x E 7776 d ≤ 0 → |(code x d i+30)/61| ≤ 127) ∧
    (level x E 3872 d ≤ 0 → |(code x d i+30)/61| ≤ 63) := by
  constructor
  · intro h
    have b := abs_le.mp (cap x E 7776 d hd (by decide) he h i).2
    rw [abs_le]
    omega
  · intro h
    have b := abs_le.mp (cap x E 3872 d hd (by decide) he h i).2
    rw [abs_le]
    omega

/--
id: F3730
from: [I0553, I0505, E03882]
keywords: [two extreme coordinates, energy, concentration, broadcast bit]

The cost of two opposite exceptions exceeds the entire row energy.
-/
theorem separate (h : Row) (small : energy h ≤ 8209^2) (i j : Fin 1024)
    (hi : 121 ≤ (h i+30)/61) (lo : (h j+30)/61 ≤ -121) : False := by
  have ne : i ≠ j := by intro e; subst i; omega
  have bound : (∑ k ∈ ({i,j}:Finset (Fin 1024)), h k ^2) ≤ energy h :=
    sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _
  rw [sum_insert (by simpa using ne),sum_singleton] at bound
  have m := pow_le_pow_left₀ (by decide : (0:ℤ)≤7351) (show 7351≤h i by omega) 2
  have n := pow_le_pow_left₀ (by decide : (0:ℤ)≤7351) (show 7351≤-h j by omega) 2
  linarith only [small,bound,m,n]

/--
id: F3731
from: [I0553, F3730, E03877, E03878, E03882]
keywords: [signed byte, shared offset, complete row, optional correction]

An honest encoding exists with one bit and no channel address.
-/
theorem bias (h : Row) (small : energy h ≤ 8209^2) :
    ∃ b : ℤ, (b = -7 ∨ b = 8) ∧
      ∀ i, -128 ≤ (h i+30)/61-b ∧ (h i+30)/61-b < 128 := by
  have lim (i : Fin 1024) : -8209 ≤ h i ∧ h i ≤ 8209 := by
    have u : h i^2 ≤ energy h :=
      single_le_sum (f:=fun k => h k^2) (fun _ _ => sq_nonneg _) (mem_univ i)
    constructor <;> nlinarith only [u,small]
  by_cases e : ∃ i, 121 ≤ (h i+30)/61
  · obtain ⟨i,t⟩ := e
    refine ⟨8,Or.inr rfl,fun j => ?_⟩
    have l := lim j
    have : ¬ (h j+30)/61 ≤ -121 := separate h small i j t
    omega
  · refine ⟨-7,Or.inl rfl,fun j => ?_⟩
    have l := lim j
    have : ¬121 ≤ (h j+30)/61 := fun k => e ⟨j,k⟩
    omega

/--
id: F3732
from: [I0553, F3513, E03887]
keywords: [adjacent divisor, thin ladder, smaller radius, integer bracket]

Retain the factor d+a in the squared spacing estimate.
-/
theorem spacing (a d R : ℤ) (ha : 0<a) (ad : a<d) (step : d≤65536*(d-a))
    (hr : 2897≤R) : a^2*(R^2+256)<d^2*R^2 := by
  have l : (2897:ℤ)^2 ≤ R^2 := pow_le_pow_left₀ (by decide) hr 2
  have j : 128*a < (d-a)*R^2 := by
    have m := mul_le_mul_of_nonneg_left l (sub_nonneg.mpr ad.le)
    linarith only [ha,ad,step,m]
  have t := mul_lt_mul_of_pos_left j (show 0<d+a by omega)
  linarith only [t,mul_pos ha (sub_pos.mpr ad)]

/--
id: F3733
from: [I0553, F3499, F3502, F3504, F3514, F3732, E03887]
keywords: [two trials, smaller scale, score crossing, exact decision]

One or two scores suffice at the reduced radius as well.
-/
theorem choose (x : Row) (E R a b d : ℤ) (ha : 0 < a) (ab : a < b) (bd : b < d)
    (step : d ≤ 65536*(d-b)) (hr : 2897 ≤ R)
    (lo : a^2*(R^2+256) < energy x+E) (hi : energy x+E ≤ b^2*(R^2+256)) :
    (level x E R b ≤ 0 ∧ test x E R a b) ∨
    (0 < level x E R b ∧ test x E R b d) := by
  have hb := ha.trans ab
  rcases le_or_gt (level x E R b) 0 with h|h
  · left
    refine ⟨h,h,code x a,?_⟩
    unfold score
    linarith only [lo,loss x a ha]
  right
  refine ⟨h,?_,code x b,h⟩
  have p : 0 ≤ energy (error x (code x d) d) := sum_nonneg fun _ _ => sq_nonneg _
  unfold level score
  linarith only [p,hi,spacing b d R hb bd step hr]

end Akita.CoordinateRadius
