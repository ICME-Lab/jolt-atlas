import Akita.RegisteredRow
import Akita.Parity

/-! I0620. Exact direction test using one plane of range words.
The coefficient of the second cap word depends only on the ladder point. -/
namespace Akita.DirectionSlack
open Finset DiscreteRadius RegisteredRow LowEnergy Residue

def cap (R : ℤ) := if R = 8192 then (8209:ℤ)^2 else (32786:ℤ)^2
def radix (d : ℤ) : ℤ := if d ≤ 2^32 then 65536 else if d ≤ 2^36 then 512 else 64
def cut (t : ℤ) := (eps-1)/t
def pair (d x : ℤ) := ∃ l h : ℤ, (0 ≤ l ∧ l < 65536) ∧ (0 ≤ h ∧ h < 65536) ∧
  x = l+radix d*h
def quad (x : ℤ) := ∃ l m h u : ℤ,
  (0 ≤ l ∧ l < 65536) ∧ (0 ≤ m ∧ m < 65536) ∧
  (0 ≤ h ∧ h < 65536) ∧ (0 ≤ u ∧ u < 65536) ∧ x = l+2^16*m+2^32*h+2^44*u

/--
id: F4224
from: [I0620, E04423]
keywords: [integer threshold, Euclidean division, sign, strict predecessor, RMSNorm]

With this quotient the tie case is included on the passing side.
-/
theorem sign (t x : ℤ) (pt : 0 < t) :
    (0 < t*x+eps ↔ 0 ≤ x+cut t) ∧ (t*x+eps ≤ 0 ↔ 0 ≤ -x-cut t-1) := by
  have e := Int.emod_add_mul_ediv (eps-1) t
  have l := Int.emod_nonneg (eps-1) pt.ne'
  have b := Int.emod_lt_of_pos (eps-1) pt
  have a : t*cut t < eps ∧ eps ≤ t*(cut t+1) := by
    rw [mul_add,mul_one]
    unfold cut
    omega
  by_cases h : 0 ≤ x+cut t
  · have s := mul_nonneg pt.le h
    rw [mul_add] at s
    omega
  · have s := mul_nonpos_of_nonneg_of_nonpos pt.le (show x+(cut t+1) ≤ 0 by omega)
    rw [mul_add] at s
    omega

/--
id: F4225
from: [I0620, E04424]
keywords: [overlapping radix, unsigned slack, bounded decomposition, 60 bits]

The fourth digit overlaps four bits. Every honest slack below 2⁶⁰
has a decomposition. Every accepted four-word sum is below 2⁶¹.
-/
theorem four (x : ℤ) :
    ((0 ≤ x ∧ x < 2^60) → quad x) ∧ (quad x → 0 ≤ x ∧ x < 2^61) := by
  constructor
  · intro h
    refine ⟨x%65536, x/65536%65536, x/2^32%4096, x/2^44, ?_⟩
    omega
  · rintro ⟨l,m,h,u,ok⟩
    omega

/--
id: F4226
from: [I0620, E04425]
keywords: [energy margin, two words, variable radix, discrete radius]

A small second coefficient narrows the margin needed for a large scale.
-/
theorem two (d x : ℤ) :
    ((0 ≤ x ∧ x < 65536*radix d) → pair d x) ∧
    (pair d x → 0 ≤ x ∧ x ≤ 65535*(1+radix d)) := by
  constructor
  · intro h
    refine ⟨x%radix d,x/radix d,?_⟩
    unfold radix at *
    split_ifs at * <;> omega
  · rintro ⟨l,h,ok⟩
    unfold radix at *
    split_ifs at * <;> omega

private theorem lim (t : ℤ) (pt : 0 < t) :
    0 ≤ cut t ∧ cut t < eps ∧ (65536 ≤ t → cut t < 2^44) := by
  have a := Int.emod_add_mul_ediv (eps-1) t
  have b := Int.emod_nonneg (eps-1) pt.ne'
  have n : 0 ≤ cut t := Int.ediv_nonneg (by decide) pt.le
  have h : t*cut t < eps := by unfold cut; omega
  have j := mul_le_mul_of_nonneg_right (show 1 ≤ t by omega) n
  rw [one_mul] at j
  refine ⟨n,by omega,fun ht => ?_⟩
  have := mul_le_mul_of_nonneg_right ht n
  unfold eps at h
  omega

private theorem scale (R : ℤ) (r : R = 32768 ∨ R = 8192) :
    0 ≤ R^2 ∧ R^2 ≤ cap R ∧ cap R ≤ 32786^2 ∧ cap R-R^2 ≤ 1180000 := by
  rcases r with r | r <;> rw [r] <;> decide

/--
id: F4227
from: [I0620, F3504]
keywords: [mixed moment, Cauchy Schwarz, nearest integer, rounding, radius]

The dot product is small relative to the divisor. The bound applies
before either score has been checked.
-/
theorem mixedBound (x h : Row) (d : ℤ) (hd : 0 < d) (hh : code x d = h)
    (n : energy h ≤ 32786^2) :
    |dot h (error x h d)| ≤ 524576*d := by
  have e := loss x d hd
  rw [hh] at e
  have s : dot h (error x h d) ^ 2 ≤ (524576*d)^2 := by
    calc
      _ ≤ energy h * energy (error x h d) := sum_mul_sq_le_sq_mul_sq univ h _
      _ ≤ 32786^2 * (256*d^2) :=
        mul_le_mul n e (sum_nonneg fun _ _ => sq_nonneg _) (by decide)
      _ = (524576*d)^2 := by ring
  have p : 0 ≤ 524576*d := by omega
  rw [abs_le]
  constructor <;> nlinarith only [s,p]

def firstGap (d N R : ℤ) := d*(R^2-N)-cut d-1
def width (d a N R z : ℤ) := (d-a)*(N+R^2)+cut a-cut d-1+z

/--
id: F4228
from: [I0620, F0058, F4226]
keywords: [signed direction, cap slack, integer energy, range membership]

The signed channel box suffices to identify the energy when its
complement to the cap has two authenticated words.
-/
theorem energyEq (h : Row) (d R Q : ℤ) (r : R = 32768 ∨ R = 8192)
    (hbox : ∀ i, |h i| ≤ 32768) (hq : pair d Q)
    (e : ((energy h+Q:ℤ):Z) = (cap R:Z)) : energy h+Q = cap R := by
  have top := scale R r
  have b := (two d Q).2 hq
  have q : Q < 2^32 := by unfold radix at b; split_ifs at b <;> omega
  have ha : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have hb : energy h ≤ 2^40 := by
    refine le_trans (b := ∑ _ : Fin 1024, (32768:ℤ)^2) (sum_le_sum ?_) (by norm_num)
    intro i _
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hbox i) 2
  exact Parity.no_wrap (M:=2^41) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) e

/--
id: F4229
from: [I0620, F0058, F4016, F4225, F4226, E04425]
keywords: [first passing score, non-wrapping, scale dependent radix, mixed moment]

Orient the equation so both sides have signed lifts. This avoids
multiplying the original score by an inverse in the field.
-/
theorem upper (p : Point) (R N C Q V : ℤ) (r : R = 32768 ∨ R = 8192)
    (nn : 0 ≤ N) (eq : N+Q = cap R) (hq : pair p.d Q)
    (hc : |C| ≤ 524576*p.d) (hv : quad V)
    (e : (firstGap p.d N R:Z) = ((2*C+V:ℤ):Z)) : firstGap p.d N R = 2*C+V := by
  have b := (two _ _).2 hq
  have h := (four V).2 hv
  have g := grid p
  have t := lim p.d (by omega)
  have l := scale R r
  have sm : |p.d*(R^2-N)| ≤ 5*2^60 := by
    rw [abs_mul,abs_of_nonneg (by omega : 0 ≤ p.d)]
    unfold radix at b
    split_ifs at b
    · exact (mul_le_mul (show p.d ≤ 2^32 by omega)
        (show |R^2-N| ≤ 32786^2 by rw [abs_le]; omega) (abs_nonneg _) (by decide)).trans (by decide)
    · exact (mul_le_mul (show p.d ≤ 2^36 by omega)
        (show |R^2-N| ≤ 65535*513 by rw [abs_le]; omega) (abs_nonneg _) (by decide)).trans (by decide)
    · exact (mul_le_mul (show p.d ≤ 2^40 by omega)
        (show |R^2-N| ≤ 65535*65 by rw [abs_le]; omega) (abs_nonneg _) (by decide)).trans (by decide)
  rw [abs_le] at sm hc
  have t' := t.2.2 g.1
  exact Parity.no_wrap (M:=6*2^60) (by unfold firstGap; rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) e

/--
id: F4230
from: [I0620, F0058, F4016, F4225]
keywords: [adjacent divisor, two slacks, threshold width, strict crossing]

The two nonnegative slacks have a small sum even for the first point
of a new band. The exceptional branch must have a nonpositive old score.
-/
theorem lower (p : Point) (R N V W J z : ℤ) (r : R = 32768 ∨ R = 8192)
    (n : 0 ≤ N ∧ N ≤ cap R) (a : 0 < p.a) (gain : 0 ≤ z ∧ z < 2^60)
    (hv : quad V) (hw : quad W) (hj : quad J)
    (e : ((V+W:ℤ):Z) = (width p.d p.a N R z:Z))
    (j : 0 < z → ((W+J:ℤ):Z) = ((z-1:ℤ):Z)) :
    V+W = width p.d p.a N R z ∧ (0 < z → W < z) := by
  have g := grid p
  have d := lim p.d (by omega)
  have b := lim p.a a
  have v := (four V).2 hv
  have w := (four W).2 hw
  have l := (four J).2 hj
  have t := scale R r
  have k : 0 ≤ (p.d-p.a)*(N+R^2) := mul_nonneg (by omega) (by omega)
  have up := mul_le_mul g.2.2.2.2.1 (show N+R^2 ≤ 2*32786^2 by omega)
    (by omega : 0 ≤ N+R^2) (by decide)
  unfold eps at b d
  refine ⟨Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega)
    (by unfold width; rw [abs_le]; omega) (by decide) e, fun zpos => ?_⟩
  have f := Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) (j zpos)
  omega

def valid (p : Point) (N C R z Q V W J : ℤ) : Prop :=
  pair p.d Q ∧ quad V ∧ quad W ∧ quad J ∧
  ((N+Q:ℤ):Z) = (cap R:Z) ∧ (firstGap p.d N R:Z) = ((2*C+V:ℤ):Z) ∧
  (p.a=0 → z=0) ∧
  (0 < p.a → ((V+W:ℤ):Z) = (width p.d p.a N R z:Z) ∧
    (0 < z → ((W+J:ℤ):Z) = ((z-1:ℤ):Z)))

def prior (p : Point) (N C R z : ℤ) := 2*p.a*(p.d*N+C)-p.a^2*(N+R^2)+eps+p.a*z

/--
id: F4231
from: [I0620, F4016, F4224, F4225, F4226, F4228, F4229, F4230]
keywords: [integer lift, score sign, sparse jump, complementary slack, raw successor]

Recover both exact score comparisons and the sign test for nonzero jumps.
-/
theorem recover (p : Point) (h : Row) (C R z Q V W J : ℤ)
    (r : R = 32768 ∨ R = 8192) (box : ∀ i, |h i| ≤ 32768)
    (gain : 0 ≤ z ∧ z < 2^60) (cm : energy h ≤ cap R → |C| ≤ 524576*p.d)
    (ok : valid p (energy h) C R z Q V W J) :
    energy h ≤ cap R ∧ |C| < 2^61 ∧
    2*p.d*(p.d*energy h+C)-p.d^2*(energy h+R^2)+eps ≤ 0 ∧
    0 < prior p (energy h) C R z ∧ (prior p (energy h) C R 0 > 0 ↔ z=0) := by
  obtain ⟨hq,hv,hw,hj,eq,e,base,w⟩ := ok
  have g := grid p
  have nn : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have q := energyEq h p.d R Q r box hq eq
  have cap' : energy h ≤ cap R := by have := (two _ _).2 hq; omega
  have c := cm cap'
  have m := upper p R _ C Q V r nn q hq c hv e
  have v := (four V).2 hv
  refine ⟨cap', by omega, ?_, ?_⟩
  · have t := (sign p.d (p.d*(energy h-R^2)+2*C) (by omega)).2.mpr
      (show 0 ≤ -(p.d*(energy h-R^2)+2*C)-cut p.d-1 by
        unfold firstGap at m; linarith only [m,v.1])
    linarith only [t]
  rcases eq_or_lt_of_le g.2.2.1 with a | a
  · simp [prior,← a,base a.symm,eps]
  obtain ⟨we,j⟩ := w a
  obtain ⟨f,y⟩ := lower p R _ V W J z r ⟨nn,cap'⟩ a gain hv hw hj we j
  have ww := (four W).2 hw
  have iff (b : ℤ) : 0 < prior p (energy h) C R b ↔ 0 ≤ W-z+b := by
    have t : prior p (energy h) C R b =
        p.a*((2*p.d-p.a)*energy h+2*C-p.a*R^2+b)+eps := by unfold prior; ring
    rw [t,(sign _ _ a).1]
    unfold firstGap at m
    unfold width at f
    have u : (2*p.d-p.a)*energy h+2*C-p.a*R^2+b+cut p.a = W-z+b := by
      linarith only [f,m]
    rw [u]
  rw [iff z,gt_iff_lt,iff 0]
  omega

/--
id: F4232
from: [I0620, F3039, F4016, F4018, F4022, F4227, F4231]
keywords: [registered first passing divisor, nearest integer, conditional soundness, word certificate]

An accepted row with the original signed digits, exact update and
predecessor change equation recovers the old crossing guarantee.
-/
theorem crossing (p : Point) (x h u l j : Row) (R z Q V W J : ℤ)
    (r : R = 32768 ∨ R = 8192) (box : ∀ i, |h i| ≤ 32768)
    (hi : ∀ i, 0 ≤ u i ∧ u i < p.m) (lo : ∀ i, 0 ≤ l i ∧ l i < 65536)
    (state : ∀ i, x i = p.d*h i+p.c*u i+l i-p.d/2)
    (jumps : ∀ i, |j i| ≤ 2)
    (gain : 0 ≤ z ∧ z < 2^60) (ge : (changeScore x h j p.a : Z) = (z:Z))
    (ok : valid p (energy h) (dot h (error x h p.d)) R z Q V W J) :
    level x eps R p.d ≤ 0 ∧ ∀ t : Point, t.d < p.d → 0 < level x eps R t.d := by
  have g := grid p
  have pd : 0 < p.d := by omega
  have hh : code x p.d = h := funext fun i => (RadiusCrossing.nearest _ _ _ pd).mpr
    (RegisteredRow.decode p _ _ _ _ (box i) (hi i) (lo i) (state i)).1
  obtain ⟨n,c,up,down,_⟩ := recover p h _ R z Q V W J r box gain
    (fun n => mixedBound x h p.d pd hh (n.trans (scale R r).2.2.1)) ok
  have nn : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have small : R=8192 → energy h ≤ 8209^2 := fun t => by simpa [cap,t] using n
  exact RegisteredRow.crossing
    ⟨p,x,h,j,u,l,R,energy h,dot h (error x h p.d),z,r,box,hi,lo,state,jumps,
      ⟨nn,n.trans (scale R r).2.2.1⟩,small,c,gain,rfl,rfl,ge,up,down⟩

/--
id: F4233
from: [I0620, F4016, E04425, E04431]
keywords: [cap slack, absolute spacing, coefficient switch, direction completeness]

For large d both the energy and the squared radius may be much larger
than the two-word cap slack. Use the prior sign to narrow their difference.
-/
theorem room (p : Point) (R N C z : ℤ) (r : R = 32768 ∨ R = 8192)
    (hn : 0 ≤ N ∧ N ≤ cap R) (hc : |C| ≤ 524576*p.d) (hz : z ≤ 2^54)
    (prev : 0 < p.a → 0 ≤ (2*p.d-p.a)*N+2*C-p.a*R^2+cut p.a+z) :
    cap R-N < 65536*radix p.d := by
  have t := scale R r
  have g := grid p
  unfold radix
  split
  · omega
  next neg =>
    have a : 65536 ≤ p.a := by omega
    have f := (lim p.a (by omega)).2.2 a
    have up := mul_le_mul g.2.2.2.2.1 (show N+R^2 ≤ 2*32786^2 by omega)
      (by omega : 0 ≤ N+R^2) (by decide)
    have m := mul_le_mul_of_nonneg_left t.2.2.2 (show 0 ≤ p.d by omega)
    have b : p.d*(cap R-N) ≤ (1180000+2*524576)*p.d+2^25*(2*32786^2)+2^44+2^54 := by
      linarith only [m,up,prev (by omega), (abs_le.mp hc).2,hz,f]
    split
    · by_contra! h
      have u := mul_le_mul_of_nonneg_left h (show 0 ≤ p.d by omega)
      omega
    · by_contra! h
      have u := mul_le_mul_of_nonneg_left h (show 0 ≤ p.d by omega)
      omega

/--
id: F4234
from: [I0620, F4016, F4018, F4019, F4021, F4224, F4225, F4226, F4227, F4233]
keywords: [two-sided completeness, overlap, sign equivalence, sparse improvement, hidden moments]

Every registered row with the actual jump policy admits word slacks,
including the base divisor, a strict tie and a nonempty jump.
-/
theorem complete (r : Certificate)
    (branch : prior r.p r.s r.m r.R 0 > 0 ↔ r.z=0) :
    ∃ Q V W J : ℤ, valid r.p r.s r.m r.R r.z Q V W J := by
  obtain ⟨h,s,m,z⟩ := lifts r
  have g := grid r.p
  have l := scale r.R r.radius
  have d : 0 < r.p.d := by omega
  have c := mixedBound r.x r.h r.p.d d h (s.le.trans r.norm.2)
  rw [m] at c
  have gz := r.gain
  have gain := delta r.p r.x r.h r.j r.signed r.jumps
    (fun i => (RegisteredRow.decode r.p _ _ _ _ (r.signed i) (r.high i) (r.low i) (r.state i)).1)
  rw [z,abs_of_nonneg gz.1] at gain
  have n : 0 ≤ r.s ∧ r.s ≤ cap r.R := by
    refine ⟨r.norm.1,?_⟩
    unfold cap
    split
    · exact r.small ‹_›
    · exact r.norm.2
  have prev (a : 0 < r.p.a) :
      0 ≤ (2*r.p.d-r.p.a)*r.s+2*r.m-r.p.a*r.R^2+cut r.p.a+r.z := by
    have t := (sign r.p.a ((2*r.p.d-r.p.a)*r.s+2*r.m-r.p.a*r.R^2+r.z) a).1.mp
      (by linarith only [r.prior])
    linarith only [t]
  have q := (two r.p.d (cap r.R-r.s)).1 ⟨by omega,room r.p _ _ _ _ r.radius n c gain prev⟩
  let V := firstGap r.p.d r.s r.R-2*r.m
  have v : 0 ≤ V := by
    have t := (sign r.p.d (r.p.d*(r.s-r.R^2)+2*r.m) d).2.mp
      (by linarith only [r.passing])
    unfold V firstGap
    linarith only [t]
  have vEq : (firstGap r.p.d r.s r.R:Z) = ((2*r.m+V:ℤ):Z) :=
    congrArg (fun x : ℤ => (x:Z)) (by unfold V; ring)
  have o := (four 0).1 (by decide)
  have base (a : r.p.a=0) : r.z=0 := branch.mp (by simp [prior,a,eps])
  rcases eq_or_lt_of_le g.2.2.1 with a | a
  · have hi := mul_le_mul (show r.p.d ≤ 2^25 by omega)
      (show r.R^2 ≤ 32786^2 by omega) l.1 (by decide)
    have k := mul_nonneg d.le n.1
    have cl := (abs_le.mp c).1
    have cc := (lim _ d).1
    have small : V < 2^60 := by
      unfold V firstGap
      rw [mul_sub]
      omega
    exact ⟨_,V,0,0,q,(four _).1 ⟨v,small⟩,o,o,by rw [show r.s+(cap r.R-r.s)=cap r.R by ring],vEq,base,by omega⟩
  let W := (2*r.p.d-r.p.a)*r.s+2*r.m-r.p.a*r.R^2+cut r.p.a+r.z
  have w : 0 ≤ W := prev a
  have sum : V+W = width r.p.d r.p.a r.s r.R r.z := by unfold V W firstGap width; ring
  have up := mul_le_mul g.2.2.2.2.1 (show r.s+r.R^2 ≤ 2*32786^2 by omega)
    (by omega : 0 ≤ r.s+r.R^2) (by decide)
  have b := (lim _ a).2.1
  have j := (lim _ d).1
  have high : V+W < 2^60 := by
    rw [sum]
    unfold width
    unfold eps at b
    omega
  have bound (nz : 0 < r.z) : W < r.z := by
    have old : prior r.p r.s r.m r.R 0 ≤ 0 := le_of_not_gt (fun t => nz.ne' (branch.mp t))
    have u := (sign r.p.a ((2*r.p.d-r.p.a)*r.s+2*r.m-r.p.a*r.R^2) a).2.mp
      (by unfold prior at old; linarith only [old])
    unfold W
    linarith only [u]
  let J := if r.z=0 then 0 else r.z-1-W
  have jj : 0 ≤ J ∧ J < 2^60 := by unfold J; split_ifs <;> omega
  refine ⟨_,V,W,J,q,(four _).1 ⟨v,by omega⟩,(four _).1 ⟨w,by omega⟩,(four _).1 jj,
    ?_,vEq,base,fun _ => ⟨by rw [sum], fun nz => ?_⟩⟩
  · rw [show r.s+(cap r.R-r.s)=cap r.R by ring]
  · unfold J
    rw [if_neg nz.ne',show W+(r.z-1-W)=r.z-1 by ring]

end Akita.DirectionSlack
