import Akita.HeadBudget

/-! I0428. Two independent fixed multipliers on an unrotated channel.
Minimize a rounding envelope on a finite box using integer certificates. -/
namespace Akita.PlainGains

def loss (d n H p q : ℤ) := 2*|d*(p*q)-n| + H*(p+q)

/--
id: F2914
from: [I0428, F2880]
keywords: [unrotated channel, normalized input, RMS root, uniform gain error]

A width-256 direct root with shift eight leaves this scalar
bound before multiplying by the combined coefficient. -/
theorem unit (S h x D : ℝ) (root : 16*S+4295 < (h+1)^2)
    (pos : 0 < h) (den : 256*h ≤ D) (member : x^2 ≤ S) :
    |x/D| ≤ 1/1023 := by
  have hD : 0 < D := by linarith
  have h1 := HeadBudget.root 16 S h root
  have h2 : (|x| * 1023)^2 ≤ (256*h)^2 := by
    rw [mul_pow,sq_abs]
    linarith [sq_nonneg h]
  have low : |x| * 1023 ≤ 256*h := by
    by_contra! bad
    nlinarith
  rw [abs_div,abs_of_pos hD,div_le_div_iff₀ hD (by norm_num),one_mul]
  exact low.trans den

/--
id: F2915
from: [I0428, F2876]
keywords: [product perturbation, final round, integer factors, uniform envelope]

A product of separately rounded outputs incurs two linear terms
and a cross term in addition to its unrounded coefficient error. -/
theorem perturb (x y p q T a b W : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hx : |x| ≤ W) (hy : |y| ≤ W) (ha : |a| ≤ 1/2) (hb : |b| ≤ 1/2) :
    2*|(p*x+a)*(q*y+b)-T*(x*y)| ≤ 2*|p*q-T| * W^2 + W*(p+q) + 1/2 := by
  have hw := (abs_nonneg x).trans hx
  have frac : (0:ℝ) ≤ 1/2 := by norm_num
  have l := mul_le_mul_of_nonneg_left (mul_le_mul hx hy (abs_nonneg _) hw) (abs_nonneg (p*q-T))
  have m := mul_le_mul_of_nonneg_left (mul_le_mul hx hb (abs_nonneg _) hw) hp
  have n := mul_le_mul_of_nonneg_left (mul_le_mul hy ha (abs_nonneg _) hw) hq
  have r := mul_le_mul ha hb (abs_nonneg _) frac
  rw [show (p*x+a)*(q*y+b)-T*(x*y) = ((p*q-T)*(x*y)+p*(x*b))+(q*(y*a)+a*b) by ring]
  have h := (abs_add_le ((p*q-T)*(x*y)+p*(x*b)) (q*(y*a)+a*b)).trans
    (add_le_add (abs_add_le _ _) (abs_add_le _ _))
  rw [abs_mul (p*q-T),abs_mul x,abs_mul p,abs_mul x,abs_mul q,abs_mul y,abs_mul a,
    abs_of_nonneg hp,abs_of_nonneg hq] at h
  linarith only [h,l,m,n,r]

/--
id: F2916
from: [I0428, F2914, F2915]
keywords: [integer certificate, fixed multiplier, triangle inequality, denominator clearing]

The integer loss is the candidate-dependent part of this
bound after clearing the common positive denominator. -/
theorem bridge (d n p q : ℤ) (T x y a b : ℝ) (hd : 0 < d) (target : (d:ℝ)*T = n)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hx : |x| ≤ 1/1023) (hy : |y| ≤ 1/1023)
    (ha : |a| ≤ 1/2) (hb : |b| ≤ 1/2) :
    2*1023^2*d*|((p:ℝ)*x+a)*((q:ℝ)*y+b)-T*(x*y)| ≤
      (loss d n (1023*d) p q : ℝ) + 1023^2*d/2 := by
  have hdp : (0:ℝ) < d := by exact_mod_cast hd
  have e := perturb x y p q T a b _ (by exact_mod_cast hp)
    (by exact_mod_cast hq) hx hy ha hb
  have h := mul_le_mul_of_nonneg_left e (show (0:ℝ) ≤ 1023^2*d by positivity)
  have eq : |(d:ℝ)*(p*q)-n| = (d:ℝ)*|p*q-T| := by
    rw [← target,← mul_sub,abs_mul,abs_of_pos hdp]
  unfold loss
  push_cast
  rw [eq]
  linarith only [h]

/--
id: F2917
from: [I0428]
keywords: [integer product, balanced factors, discrete chord, sum constraint]

Among all smaller nonnegative sums, the product lies below
the chord from zero to the balanced product at the upper sum. -/
theorem chord (u v x y : ℤ) (near : u ≤ v ∧ v ≤ u+1)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (sm : x+y ≤ u+v) :
    (u+v)*(x*y) ≤ (x+y)*(u*v) := by
  have ub : (u+v)^2 ≤ 4*(u*v)+1 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr near.1) (sub_nonneg.mpr near.2)]
  have xy : 4*(x*y) ≤ (x+y)^2 := by nlinarith [sq_nonneg (x-y)]
  rcases sm.eq_or_lt with eq|lt
  · have a : x*y ≤ u*v := by rw [eq] at xy; omega
    rw [eq]
    exact mul_le_mul_of_nonneg_left a (by omega)
  · have c : (u+v)*(x+y) ≤ 4*(u*v) := by
      have a := mul_le_mul_of_nonneg_left (show x+y ≤ u+v-1 by omega)
        (show 0 ≤ u+v by omega)
      nlinarith
    linarith only [mul_le_mul_of_nonneg_left xy (show 0 ≤ u+v by omega),
      mul_le_mul_of_nonneg_left c (show 0 ≤ x+y by omega)]

/--
id: F2918
from: [I0428, F2917]
keywords: [integer error, balanced product, endpoint minimum, global certificate]

The zero pair and the top balanced pair cover every smaller sum
when the latter product remains below target. -/
theorem low (d n H u v x y : ℤ) (hd : 0 ≤ d) (hn : 0 ≤ n)
    (near : u ≤ v ∧ v ≤ u+1) (small : d*(u*v) ≤ n)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (sm : x+y ≤ u+v) :
    min (loss d n H 0 0) (loss d n H u v) ≤ loss d n H x y := by
  by_cases z : u+v=0
  · have xx : x=0 := by omega
    have yy : y=0 := by omega
    rw [xx,yy]
    exact min_le_left _ _
  have h := mul_le_mul_of_nonneg_left (chord u v x y near hx hy sm) hd
  have a := mul_le_mul_of_nonneg_left (neg_le_abs (d*(x*y)-n)) (show 0 ≤ u+v by omega)
  have c : (u+v-(x+y))*loss d n H 0 0 + (x+y)*loss d n H u v ≤
      (u+v)*loss d n H x y := by
    unfold loss
    rw [zero_mul,mul_zero,zero_sub,abs_neg,abs_of_nonneg hn,
       abs_of_nonpos (sub_nonpos.mpr small)]
    linarith only [a,h]
  by_contra! bad
  rw [lt_min_iff] at bad
  have l := mul_le_mul_of_nonneg_left bad.1.le (show 0 ≤ u+v-(x+y) by omega)
  have r := mul_le_mul_of_nonneg_left bad.2.le (show 0 ≤ x+y by omega)
  by_cases t : x+y=0
  · linarith only [c,r,mul_lt_mul_of_pos_left bad.1 (show 0 < u+v-(x+y) by omega)]
  · linarith only [c,l,mul_lt_mul_of_pos_left bad.2 (show 0 < x+y by omega)]

/--
id: F2919
from: [I0428]
keywords: [fixed sum, neighboring product, factor ordering, nearest product]

On either side of an ordered pair, the nearest distinct product
at the same sum is one integer step away. -/
theorem neighbor (p q x y : ℤ) (order : p ≤ q) (other : x ≤ y) (same : x+y=p+q) :
    (x<p → x*y ≤ p*q-(q-p+1)) ∧ (p<x → p*q+(q-p-1) ≤ x*y ∧ p+1<q) := by
  constructor
  · intro h
    have e := mul_nonneg (show 0 ≤ p-1-x by omega) (show 0 ≤ q+1-x by omega)
    rw [show y=p+q-x by omega]
    nlinarith only [e]
  · intro h
    have e := mul_nonneg (show 0 ≤ x-(p+1) by omega) (show 0 ≤ q-1-x by omega)
    rw [show y=p+q-x by omega]
    exact ⟨by nlinarith only [e],by omega⟩

/--
id: F2920
from: [I0428, F2919]
keywords: [absolute loss, sum slice, neighboring products, optimality certificate]

At most two adjacent-product comparisons certify a fixed sum. -/
theorem fixed (d n H C p q x y : ℤ) (hd : 0 ≤ d) (order : p ≤ q)
    (other : x ≤ y) (same : x+y=p+q) (cap : y ≤ C)
    (lowSide : q=C ∨ 2*(d*(p*q)-n) ≤ d*(q-p+1))
    (highSide : q≤p+1 ∨ 2*(n-d*(p*q)) ≤ d*(q-p-1)) :
    loss d n H p q ≤ loss d n H x y := by
  unfold loss
  rw [same]
  obtain ⟨l,r⟩ := neighbor p q x y order other same
  rcases lt_trichotomy x p with lt|eq|gt
  · have h := mul_le_mul_of_nonneg_left (l lt) hd
    have e := lowSide.resolve_left (by omega)
    have a := neg_le_abs (d*(x*y)-n)
    have b := le_abs_self (d*(x*y)-n)
    rcases le_total 0 (d*(p*q)-n) with h1|h1
    · rw [abs_of_nonneg h1]
      linarith
    · rw [abs_of_nonpos h1]
      nlinarith [mul_nonneg hd (show 0 ≤ q-p+1 by omega)]
  · rw [eq,show y=q by omega]
  · obtain ⟨up,diff⟩ := r gt
    have h := mul_le_mul_of_nonneg_left up hd
    have e := highSide.resolve_left (by omega)
    have a := le_abs_self (d*(x*y)-n)
    rcases le_total 0 (d*(p*q)-n) with h1|h1
    · rw [abs_of_nonneg h1]
      nlinarith [mul_nonneg hd (show 0 ≤ q-p-1 by omega)]
    · rw [abs_of_nonpos h1]
      linarith

/--
id: F2921
from: [I0428]
keywords: [larger sum, box cap, product error, one step penalty]

An extra unit of factor sum covers a small product residual.
When the larger factor binds at the cap, every larger sum may
instead force an even larger excess product. -/
theorem high (d n H C p q x y : ℤ) (hd : 0 ≤ d) (hh : 0 ≤ H)
    (hp : 0 ≤ p) (large : p+q < x+y) (cx : x ≤ C) (cy : y ≤ C)
    (stop : 2*|d*(p*q)-n| ≤ H ∨ (q=C ∧ n ≤ d*(p*q))) :
    loss d n H p q ≤ loss d n H x y := by
  unfold loss
  have inc := mul_le_mul_of_nonneg_left (show p+q+1 ≤ x+y by omega) hh
  rcases stop with near|⟨eq,excess⟩
  · linarith [abs_nonneg (d*(x*y)-n)]
  · have minProd : p*q ≤ x*y := by
      have a := mul_nonneg (sub_nonneg.mpr cx) (sub_nonneg.mpr cy)
      rw [eq]
      nlinarith [mul_le_mul_of_nonneg_left (show p+C ≤ x+y by omega) (show 0 ≤ C by omega)]
    rw [abs_of_nonneg (sub_nonneg.mpr excess)]
    linarith [mul_le_mul_of_nonneg_left minProd hd,le_abs_self (d*(x*y)-n)]

/--
id: F2922
from: [I0428, F2918, F2920, F2921]
keywords: [global grid optimum, bounded gain, factor pair, integer certificate]

Three pairs suffice under these checkable integer inequalities.
Signs can be put into the two original coordinates. -/
theorem certificate (d n H C u v p q x y : ℤ) (hd : 0 ≤ d) (hn : 0 ≤ n) (hh : 0 ≤ H)
    (near : u ≤ v ∧ v ≤ u+1) (small : d*(u*v) ≤ n)
    (hp : 0 ≤ p) (order : p ≤ q) (seq : u+v+1=p+q)
    (lowSide : q=C ∨ 2*(d*(p*q)-n) ≤ d*(q-p+1))
    (highSide : q≤p+1 ∨ 2*(n-d*(p*q)) ≤ d*(q-p-1))
    (stop : 2*|d*(p*q)-n| ≤ H ∨ (q=C ∧ n ≤ d*(p*q)))
    (hx : 0 ≤ x) (xy : x ≤ y) (cy : y ≤ C) :
    min (loss d n H 0 0) (min (loss d n H u v) (loss d n H p q)) ≤ loss d n H x y := by
  rcases lt_trichotomy (x+y) (p+q) with lt|eq|gt
  · have h := low d n H u v x y hd hn near small hx (by omega) (by omega)
    rw [← min_assoc]
    exact (min_le_left _ _).trans h
  · exact (min_le_right _ _).trans ((min_le_right _ _).trans
      (fixed d n H C p q x y hd order xy eq cy lowSide highSide))
  · exact (min_le_right _ _).trans ((min_le_right _ _).trans
      (high d n H C p q x y hd hh hp gt (xy.trans cy) cy stop))

/--
id: F2923
from: [I0428, F2920, F2921]
keywords: [grid cutoff, integer square root, factor difference, sum penalty]

For boxes up to 260000, the first sum reaching the real target
automatically passes the larger-sum test if the two neighbor
inequalities hold. -/
theorem automatic (d n C p q : ℤ) (hd : 0 < d) (order : p ≤ q)
    (cap : q ≤ C) (small : C ≤ 260000)
    (floorSum : d*(p+q-1)^2 < 4*n) (ceilSum : 4*n ≤ d*(p+q)^2)
    (lowSide : q=C ∨ 2*(d*(p*q)-n) ≤ d*(q-p+1))
    (highSide : q≤p+1 ∨ 2*(n-d*(p*q)) ≤ d*(q-p-1)) :
    2*|d*(p*q)-n| ≤ 1023*d ∨ (q=C ∧ n ≤ d*(p*q)) := by
  have narrow : q-p ≤ 1022 := by
    by_contra! h
    have near := highSide.resolve_left (by omega)
    have e : 2*(p+q) + 2*(q-p-1) ≤ (q-p)^2 + 1 := by
      nlinarith only [show p+q ≤ 520000 by omega,
        mul_nonneg (show 0 ≤ q-p-1023 by omega) (show 0 ≤ q-p+1021 by omega)]
    linarith only [mul_le_mul_of_nonneg_left e hd.le,near,floorSum]
  rcases le_total n (d*(p*q)) with h|h
  · rcases lowSide with atCap|lo
    · exact .inr ⟨atCap,h⟩
    left
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith only [lo,mul_le_mul_of_nonneg_left narrow hd.le]
  · left
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    rcases highSide with hi|hi
    · have e : (p+q)^2 ≤ 4*(p*q)+1 := by
        nlinarith [mul_nonneg (sub_nonneg.mpr order) (sub_nonneg.mpr hi)]
      linarith only [ceilSum,mul_le_mul_of_nonneg_left e hd.le,hd]
    · linarith only [hi,mul_le_mul_of_nonneg_left narrow hd.le,hd]

end Akita.PlainGains
