import Akita.RadiusPivot

/-! I0452. An integer bracket and a bounded number of unit increases
for the host, with no square root in the checked relation. -/
namespace Akita.RadiusSearch
open Finset RadiusCrossing

def high (m : ℤ) := 1 + 65535*((m-23164)/(65535*23164)+1)
def low (m : ℤ) := 1 + 65535*((m-23177)/(65535*23177))
def size (x : I → ℤ) := ∑ i, (x i)^2
def row (x : I → ℤ) (d : ℤ) (i : I) := rn (x i) d

/--
id: F3081
from: [I0452, F3041, F3044, F3047, E03187]
keywords: [divisor lattice, search interval, epsilon, integer alignment]

Both endpoint divisors exist on the original lattice and meet the
two-sided bounds needed to limit the work in the bracket. -/
theorem endpoints (m : ℤ) (a : epsMin ≤ m) (b : m ≤ 5000000*2^40) :
    65536 ≤ low m ∧ low m < high m ∧ high m ≤ 2^48 ∧
    low m % 65535 = 1 ∧ high m % 65535 = 1 ∧
    23163*high m ≤ m ∧ m+1 ≤ 23164*high m ∧
    23177*low m ≤ m ∧ m+1 ≤ 23178*low m := by
  unfold epsMin at a
  unfold low high
  omega

/--
id: F3082
from: [I0452, F1114, E03187, E03191]
keywords: [Cauchy-Schwarz, integer envelope, absolute sum, 129 dimensions]

An integer upper bound on the Euclidean norm also controls the sum
of absolute magnitudes with a rational constant just above √129. -/
theorem taxicab (x : I → ℤ) (W : ℤ) (hp : 0 ≤ W) (h : size x ≤ W^2) :
    100*(∑ i, |x i|) ≤ 1136*W := by
  have a := sum_mul_sq_le_sq_mul_sq univ (fun _ : I => (1:ℤ)) (fun i => |x i|)
  simp only [one_mul,one_pow,sq_abs,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at a
  norm_num at a
  unfold size at h
  by_contra! e
  have z := pow_lt_pow_left₀ e (by positivity) (by decide : (2:ℕ) ≠ 0)
  linarith only [a,h,z,sq_nonneg W]

/--
id: F3083
from: [I0452, F3082, E03191]
keywords: [rounding radius, integer norm, upper bound, half unit]

A componentwise error of at most d/2 increases a norm bound by
at most 23d/4. This also works with the vectors exchanged. -/
theorem rounded (x y : I → ℤ) (W d : ℤ) (wp : 0 ≤ W) (hp : 0 ≤ d)
    (h : size x ≤ W^2) (e : ∀ i, 2*|y i| ≤ 2*|x i|+d) :
    16*size y ≤ (4*W+23*d)^2 := by
  have a (i : I) : 4*(y i)^2 ≤ 4*(x i)^2+4*d*|x i|+d^2 := by
    have q := pow_le_pow_left₀ (by positivity) (e i) 2
    nlinarith only [q,sq_abs (y i),sq_abs (x i)]
  have t := sum_le_sum (s:=univ) fun i _ => a i
  rw [← mul_sum,sum_add_distrib,sum_add_distrib,← mul_sum,← mul_sum,
    sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at t
  have r := mul_le_mul_of_nonneg_left (taxicab x W wp h) hp
  unfold size at h ⊢
  norm_num at t
  linarith only [h,r,t,sq_nonneg d,mul_nonneg wp hp]

/--
id: F3084
from: [I0452, F3039, F3058, E03165, E03187]
keywords: [integer threshold, signed nearest, tie, event ordering]

A negative numerator crosses an exact half one unit later in doubled
magnitude. No division by a signed quantity is needed. -/
theorem event (x d k : ℤ) (dp : 0 < d) :
    k ≤ |rn x d| ↔ d*(2*k-1) ≤ 2*|x|-(if x<0 then 1 else 0) := by
  have h := (nearest x d _ dp).mp rfl
  have z := RadiusPivot.sign x d dp
  by_cases b : x<0
  · rw [if_pos b,abs_of_neg b,abs_of_nonpos (z.2 b.le)]
    constructor
    · intro a
      linarith only [mul_le_mul_of_nonneg_left a dp.le,show 2*(x-d*rn x d)+1 ≤ d by omega]
    · intro a
      by_contra! q
      linarith only [a,h.1,mul_le_mul_of_nonneg_left (show -rn x d+1 ≤ k by omega) dp.le]
  · rw [if_neg b,abs_of_nonneg (le_of_not_gt b),abs_of_nonneg (z.1 (le_of_not_gt b))]
    constructor
    · intro a
      linarith only [mul_le_mul_of_nonneg_left a dp.le,h.1]
    · intro a
      by_contra! q
      linarith only [a,h.2,mul_le_mul_of_nonneg_left (show rn x d+1 ≤ k by omega) dp.le]

/--
id: F3085
from: [I0452, F3039, F3083, E03191]
keywords: [signed code, squared norm, nearest division, bracket]

Both integer endpoints are strict, independent of all ties. -/
theorem bracket (x : I → ℤ) (d : ℤ) (dp : 0 < d) :
    (size x ≤ (23164*d)^2 → size (row x d) ≤ budget) ∧
    ((23177*d)^2 ≤ size x → budget < size (row x d)) := by
  let y : I → ℤ := fun i => d*row x d i
  have ym (i : I) : -d ≤ 2*(x i-y i) ∧ 2*(x i-y i) < d :=
    (nearest (x i) d _ dp).mp rfl
  have eq : size y = d^2 * size (row x d) := by
    simp only [size,y,mul_pow,mul_sum]
  constructor
  · intro h
    have b := rounded x y _ d (by positivity) dp.le h (by
      intro i
      have := ym i
      have h1 := le_abs_self (x i)
      have h2 := neg_le_abs (x i)
      rcases le_total 0 (y i) with p|p
      · rw [abs_of_nonneg p]; omega
      · rw [abs_of_nonpos p]; omega)
    rw [eq] at b
    apply (mul_le_mul_iff_right₀ (show 0<d^2 by positivity)).mp
    unfold budget
    linarith only [b,sq_nonneg d]
  · intro h
    by_contra! bad
    have c : size y ≤ (23171*d)^2 := by
      rw [eq]
      unfold budget at bad
      linarith only [sq_nonneg d,mul_le_mul_of_nonneg_left bad (sq_nonneg d)]
    have b := rounded y x _ d (by positivity) dp.le c (by
      intro i
      have := ym i
      have h1 := le_abs_self (y i)
      have h2 := neg_le_abs (y i)
      rcases le_total 0 (x i) with p|p
      · rw [abs_of_nonneg p]; omega
      · rw [abs_of_nonpos p]; omega)
    linarith only [h,b,show 0<d^2 by positivity]

/--
id: F3086
from: [I0452, F3039, F3058, F3082, E03187, E03191]
keywords: [unit jumps, monotone magnitude, Cauchy-Schwarz, search cost]

On a collinear segment covering at most 15 units in normalized length,
the two endpoint codes differ by at most 299 total magnitude units. -/
theorem jumps (x : I → ℤ) (a b W : ℤ) (hp : 0 < b) (ord : b ≤ a) (wp : 0 ≤ W)
    (cap : size x ≤ W^2) (length : W*(a-b) ≤ 15*a*b) :
    (∑ i, (|row x b i|-|row x a i|)) ≤ 299 := by
  have ap := hp.trans_le ord
  have err (d : ℤ) (dp : 0 < d) (i : I) :
      -d ≤ 2*(|x i|-d*|row x d i|) ∧ 2*(|x i|-d*|row x d i|) ≤ d := by
    have e : -d ≤ 2*(x i-d*row x d i) ∧ 2*(x i-d*row x d i)<d :=
      (nearest (x i) d _ dp).mp rfl
    have s := RadiusPivot.sign (x i) d dp
    unfold row at *
    rcases le_total 0 (x i) with p|p
    · rw [abs_of_nonneg p,abs_of_nonneg (s.1 p)]
      omega
    · rw [abs_of_nonpos p,abs_of_nonpos (s.2 p),mul_neg]
      omega
  have each (i : I) : (a*b)*(|row x b i|-|row x a i|) ≤ (a-b)*|x i|+a*b := by
    linarith only [mul_le_mul_of_nonneg_left (err a ap i).2 hp.le,
      mul_le_mul_of_nonneg_left (err b hp i).1 ap.le]
  have t := sum_le_sum (s:=univ) fun i _ => each i
  rw [← mul_sum,sum_add_distrib,← mul_sum,sum_const,
    card_univ,Fintype.card_fin,nsmul_eq_mul] at t
  norm_num at t
  have cs := mul_le_mul_of_nonneg_left (taxicab x W wp cap) (sub_nonneg.mpr ord)
  by_contra! bad
  have large := mul_le_mul_of_nonneg_left
    (show (300:ℤ) ≤ ∑ i, (|row x b i|-|row x a i|) by omega) (mul_nonneg ap.le hp.le)
  rw [sum_sub_distrib] at large
  linarith only [t,cs,length,large,mul_pos ap hp]

/--
id: F3087
from: [I0452, F3040, F3081, F3085, F3086, E03187, E03191]
keywords: [integer square root, range search, bounded events, RMSNorm]

A single integer norm bracket suffices. No transcript access to m,
the search trajectory or the real radius is required. -/
theorem work (x : I → ℤ) (m : ℤ) (mp : 0 ≤ m)
    (hm : m^2 ≤ size x ∧ size x < (m+1)^2)
    (eps : epsMin ≤ x 128) (cap : size x ≤ (5000000*2^40)^2) :
    size (row x (high m)) ≤ budget ∧ budget < size (row x (low m)) ∧
    (∑ i, (|row x (low m) i|-|row x (high m) i|)) ≤ 299 ∧
      ∀ i, |row x (high m) i| ≤ |row x (low m) i| := by
  have one : (x 128)^2 ≤ size x :=
    single_le_sum (f:=fun i => (x i)^2) (fun _ _ => sq_nonneg _) (mem_univ 128)
  have lo : epsMin ≤ m := by
    by_contra! e
    have b := pow_le_pow_left₀ (by omega : 0 ≤ m+1)
      (show m+1 ≤ x 128 by omega) 2
    omega
  have hi : m ≤ 5000000*2^40 := by nlinarith only [hm.1,cap,mp]
  obtain ⟨a,b,_,_,_,r,s,t,u⟩ := endpoints m lo hi
  have l : 0 < low m := by omega
  have h := l.trans b
  have g : (m+1)*(high m-low m) ≤ 15*high m*low m := by
    linarith only [mul_le_mul_of_nonneg_right u h.le,
      mul_le_mul_of_nonneg_right (show 23163*high m ≤ m+1 by omega) l.le]
  exact ⟨(bracket _ _ h).1 (hm.2.le.trans (pow_le_pow_left₀ (by omega) s _)),
    (bracket _ _ l).2 ((pow_le_pow_left₀ (by omega) t _).trans hm.1),
    jumps x _ _ _ l b.le (by omega) hm.2.le g,fun i => mag _ _ _ l b.le⟩

end Akita.RadiusSearch
