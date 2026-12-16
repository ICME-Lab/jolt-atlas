import Akita.DiscreteRadius

/-! I0522. A trimmed dyadic divisor ladder with one virtual low word. -/
namespace Akita.RadiusLadder
open Finset SharedDivisor DiscreteRadius LowEnergy Residue
def up (x q : ℤ) := (x+q-1)/q
def initial (m : ℤ) := up (32768*m-65536) (m-1)+1
def slot (m t : ℤ) := max (initial m) (up (t-65536) (m-1))
def valueAt (m c : ℤ) := 65536+(m-1)*c
def before (m c : ℤ) := if c=initial m then 32768*m else valueAt m c-(m-1)

private theorem ceiling (x q : ℤ) (hq : 0 < q) :
    q*up x q-q < x ∧ x ≤ q*up x q := by
  have e := Int.emod_add_mul_ediv (x+q-1) q
  have l := Int.emod_nonneg (x+q-1) hq.ne'
  have h := Int.emod_lt_of_pos (x+q-1) hq
  unfold up
  omega

/--
id: F3509
from: [I0522, E03669, E03670]
keywords: [divisor ladder, trimmed band, transition, endpoint]

Trimming the lower edge leaves the upper endpoint and removes all
anomalously short steps at powers of two.
-/
theorem start (m : ℤ) (hm : 2 ≤ m) :
    1 ≤ initial m ∧ initial m ≤ 65536 ∧
    32768*m+(m-1) ≤ valueAt m (initial m) ∧
    valueAt m (initial m) < 32768*m+2*(m-1) := by
  have q : 0 < m-1 := by omega
  have p := ceiling (32768*m-65536) (m-1) q
  have a : 32768*m+(m-1) ≤ valueAt m (initial m) ∧
      valueAt m (initial m) < 32768*m+2*(m-1) := by
    rw [valueAt,initial,mul_add,mul_one]
    omega
  have b := a
  unfold valueAt at b
  refine ⟨?_,?_,a⟩
  · by_contra! h
    have e := mul_nonpos_of_nonneg_of_nonpos q.le (show initial m ≤ 0 by omega)
    omega
  by_contra! h
  have e := mul_le_mul_of_nonneg_left h.le q.le
  linarith only [hm,e,b.2]

/--
id: F3510
from: [I0522, F3509, E03670]
keywords: [ceiling, dyadic ladder, adjacent divisors, neighboring band]

Snap any positive integer in a band to its first admissible scale.
The predecessor can be the top endpoint of the previous band.
-/
theorem snap (m t : ℤ) (hm : 2 ≤ m) (ht : 32768*m < t ∧ t ≤ 65536*m) :
    initial m ≤ slot m t ∧ slot m t ≤ 65536 ∧
    before m (slot m t) < t ∧ t ≤ valueAt m (slot m t) := by
  have q : 0 < m-1 := by omega
  have c := ceiling (t-65536) (m-1) q
  have st := start m hm
  have top : up (t-65536) (m-1) ≤ 65536 := by
    by_contra! h
    have e := mul_le_mul_of_nonneg_left (show 65536+1 ≤ up (t-65536) (m-1) by omega) q.le
    linarith only [ht.2,e,c.1]
  refine ⟨le_max_left _ _,max_le st.2.1 top,?_,?_⟩
  · unfold before
    split_ifs with eq
    · exact ht.1
    have l : initial m < slot m t := lt_of_le_of_ne (le_max_left _ _) (Ne.symm eq)
    have b : slot m t = up (t-65536) (m-1) := by unfold slot at *; omega
    rw [b,valueAt]
    omega
  have e := mul_le_mul_of_nonneg_left (le_max_right (initial m) (up (t-65536) (m-1))) q.le
  unfold valueAt slot
  omega

/--
id: F3511
from: [I0522, F3509, E03669, E03670]
keywords: [relative step, radius error, adjacent bound, common stride]

Both sides of the relative spacing hold at every predecessor.
-/
theorem gap (m c : ℤ) (hm : 2 ≤ m) (hc : initial m ≤ c ∧ c ≤ 65536) :
    let d := valueAt m c
    let a := before m c
    32768*m ≤ a ∧ d ≤ 65536*m ∧ m-1 ≤ d-a ∧ d-a < 2*(m-1) ∧
      d ≤ 131072*(d-a) ∧ 16384*(d-a) < a := by
  have st := start m hm
  have cap : valueAt m c ≤ 65536*m := by
    unfold valueAt
    linarith only [mul_le_mul_of_nonneg_left hc.2 (show 0 ≤ m-1 by omega)]
  have b : 32768*m ≤ before m c ∧ m-1 ≤ valueAt m c-before m c ∧
      valueAt m c-before m c < 2*(m-1) := by
    unfold before
    split_ifs with e
    · rw [e]
      omega
    have l : initial m+1 ≤ c := by omega
    have high : valueAt m (initial m)+(m-1) ≤ valueAt m c := by
      unfold valueAt
      linarith only [mul_le_mul_of_nonneg_left l (show 0 ≤ m-1 by omega)]
    omega
  dsimp only
  omega

/--
id: F3512
from: [I0522, F1749, F3039, F3509, E03669]
keywords: [typed range, virtual low, residual interval, signed nearest]

One k-bit high digit and one ordinary low digit describe the whole
signed rounding interval even when k exceeds a word.
-/
theorem digits (m c x h : ℤ) (hm : 2 ≤ m) (hc : initial m ≤ c ∧ c ≤ 65536) :
    let d := valueAt m c
    RadiusCrossing.rn x d = h ↔
      ∃ u, low m u ∧ low 65536 (x+d/2-d*h-c*u) := by
  have cc : 0 < c := by have := (start m hm).1; omega
  have pos : 0 < valueAt m c := by
    unfold valueAt
    have := mul_pos (show 0 < m-1 by omega) cc
    omega
  let d := valueAt m c
  have e := IntervalStride.image 65536 (m-1) c (x+d/2-d*h) (by omega) ⟨cc,hc.2⟩
  rw [mul_comm c (m-1)] at e
  change _ ↔ low d _ at e
  change RadiusCrossing.rn x d = h ↔ _
  rw [RadiusCrossing.nearest _ _ _ pos]
  have b : -d ≤ 2*(x-d*h) ∧ 2*(x-d*h) < d ↔ low d (x+d/2-d*h) := by
    unfold low
    omega
  rw [b,← e]
  unfold IntervalStride.enc low
  exact exists_congr fun u => by dsimp [d]; omega

/--
id: F3513
from: [I0522, F3505, F3511, E03669, E03670]
keywords: [two candidates, integer bracket, radius envelope, neighboring scales]

If the smaller denominator in the root estimate snaps to a, the
next grid point d is already at least the exact energy threshold.
-/
theorem spread (a d R : ℤ) (ha : 0 < a) (ad : a < d)
    (step : d ≤ 131072*(d-a)) (hr : 8192 ≤ R) :
    a^2*(R^2+256) < d^2*R^2 := by
  have l : (8192:ℤ)^2 ≤ R^2 := pow_le_pow_left₀ (by decide) hr 2
  have j : 256*a < (d-a)*R^2 := by
    have m := mul_le_mul_of_nonneg_left l (sub_nonneg.mpr ad.le)
    linarith only [ha,ad,step,m]
  have u := mul_lt_mul_of_pos_left j (show 0 < d+a by omega)
  linarith only [u,mul_pos ha (ha.trans ad)]

/--
id: F3514
from: [I0522, F3499, F3502, F3504, F3513, E03669, E03670]
keywords: [one or two evaluations, first crossing, discrete score, exact decision]

For an internal bottom candidate b use the first lower bracket test
with a as its predecessor. One extra score at most decides the crossing.
-/
theorem choose (x : Row) (E R a b d : ℤ) (ha : 0 < a) (ab : a < b) (bd : b < d)
    (step : d ≤ 131072*(d-b)) (hr : 8192 ≤ R)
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
  linarith only [p,hi,spread b d R hb bd step hr]

/--
id: F3515
from: [I0522, F3505, F3511, E03670]
keywords: [radius distortion, stabilized norm, rational comparison, signed direction]

The exact squared normalized radius lies within two explicit rational
multiples of the selected target. The upper endpoint includes rounding.
-/
theorem radial (x : Row) (E R a d : ℤ) (ha : 0 < a) (ad : a < d)
    (gap' : 16384*(d-a) < a) (hr : 8192 ≤ R) (t : test x E R a d) :
    (16383*d*R)^2 < 16384^2*(energy x+E) ∧
      16384^2*(energy x+E) ≤ (16385*d*R)^2 := by
  obtain ⟨lo,hi⟩ := bracket x E R a d (ha.trans ad) t
  have bound : (16383*d)^2 ≤ (16384*a)^2 :=
    pow_le_pow_left₀ (by omega) (by omega) 2
  have l := mul_le_mul_of_nonneg_right bound (sq_nonneg R)
  have high : 16384^2*(R^2+256) ≤ 16385^2*R^2 := by
    have b : (8192:ℤ)^2 ≤ R^2 := pow_le_pow_left₀ (by decide) hr 2
    linarith only [b]
  have u := mul_le_mul_of_nonneg_left high (sq_nonneg d)
  exact ⟨by linarith only [l,lo], by linarith only [hi,u]⟩

/--
id: F3516
from: [I0522, F3055, F3504, F3515, E03670]
keywords: [normalized direction, Euclidean distance, gain, scale distortion]

The unit vector may have a missing stabilizer component. Use the
bound on its norm and allow any amplitude in the certified interval.
-/
theorem direction {I : Type*} [Fintype I] (x h : I → ℝ) (r R t : ℝ)
    (hx : ∑ i, x i^2 ≤ 1) (hh : ∑ i, (h i-r*x i)^2 ≤ 256)
    (ht : 0 < t) (gap' : |r-R| ≤ t) :
    ∑ i, (h i-R*x i)^2 ≤ (16+t)^2 := by
  have b : ∑ i, ((r-R)*x i)^2 ≤ t^2 := by
    simp only [mul_pow,← mul_sum]
    have sq := pow_le_pow_left₀ (abs_nonneg _) gap' 2
    rw [sq_abs] at sq
    exact (mul_le_mul_of_nonneg_left hx (sq_nonneg (r-R))).trans (by simpa using sq)
  apply le_of_mul_le_mul_left _ (show 0 < 16*t by positivity)
  have per (i : I) : 16*t*(h i-R*x i)^2 ≤
      (16+t)*(t*(h i-r*x i)^2+16*((r-R)*x i)^2) := by
    linarith only [sq_nonneg (t*(h i-r*x i)-16*((r-R)*x i))]
  rw [mul_sum]
  apply (sum_le_sum (s:=univ) fun i _ => per i).trans
  rw [← mul_sum,sum_add_distrib,← mul_sum,← mul_sum]
  apply (mul_le_mul_of_nonneg_left
    (add_le_add (mul_le_mul_of_nonneg_left hh ht.le)
      (mul_le_mul_of_nonneg_left b (by norm_num : (0:ℝ) ≤ 16)))
    (show 0 ≤ 16+t by linarith)).trans
  apply le_of_eq
  ring

end Akita.RadiusLadder
