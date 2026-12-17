import Akita.SlackFold

/-! I0636. Certify an interior stride by conservative affine functions.
The explicit branch keeps the registered proof for every other row. -/
namespace Akita.HiddenStride
open Finset DiscreteRadius RegisteredRow LowEnergy Residue RadiusLadder DirectionSlack

/--
id: F4330
from: [I0636, E04550]
keywords: [one-byte directory, subinterval, parity, ladder band]

The 192 unused labels have unique decoded band, parity and bucket.
-/
theorem label (k p b : ℕ) (hk : 1 ≤ k ∧ k ≤ 16) (hp : p < 2) (hb : b < 6) :
    let a := 64+(k-1)+16*p+32*b
    64 ≤ a ∧ a < 256 ∧ 1+(a-64)%16=k ∧ (a-64)/16%2=p ∧ (a-64)/32=b := by
  dsimp only
  omega

/--
id: F4331
from: [I0636, F0058, F4330]
keywords: [parity, complement, range words, signed half divisor]

Two nonnegative words constrain the stride in the declared interval.
The half-divisor and shifted divisor share the same new variable.
-/
theorem interval (L w i j q : ℤ) (hw : 0 ≤ w ∧ w ≤ 32767)
    (hi : 0 ≤ i ∧ i < 65536) (hj : 0 ≤ j ∧ j < 65536)
    (he : ((i+j:ℤ):Z)=(w:Z)) :
    let c := L+2*i
    let d := 65536+q*c
    let d₀ := 65536+q*L
    L ≤ c ∧ c ≤ L+2*w ∧ c%2=L%2 ∧ d=d₀+2*q*i ∧ d/2=d₀/2+q*i := by
  have e := Parity.no_wrap (M:=131072) (p:=RoundTie.P) (a:=i+j) (b:=w)
    (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) he
  dsimp only
  have t : 65536+q*(L+2*i) = 65536+q*L+2*(q*i) := by ring
  exact ⟨by omega,by omega,by omega,by ring,by omega⟩

/--
id: F4332
from: [I0636, F4016, F4331]
keywords: [registered scale, interior predecessor, dyadic band, stride]

An interior row in the first sixteen bands gives an original
registered point with the simple predecessor and small radix.
-/
theorem registered (k : ℕ) (m c : ℤ) (hk : k ≤ 16) (hm : m=2^k)
    (mb : 2 ≤ m ∧ m ≤ 65536) (hc : initial m < c) (box : 2 ≤ c ∧ c ≤ 65536) :
    ∃ p : Point, p.c=c ∧ p.m=m ∧ p.d=65536+(m-1)*c ∧
      p.a=p.d-(m-1) ∧ 0<p.a ∧ p.d ≤ 2^32 ∧ radix p.d = 65536 := by
  have small : valueAt m c ≤ 2^32 := by
    unfold valueAt
    have h := mul_le_mul (show m-1 ≤ 65535 by omega) box.2 (by omega) (by decide)
    omega
  have pos : 0 < before m c := by
    simp only [before,if_neg hc.ne',valueAt]
    have h := mul_le_mul_of_nonneg_left box.1 (show 0 ≤ m-1 by omega)
    omega
  let p : Point := ⟨k,m,c,before m c,hm,by omega,
    Or.inr ⟨mb.1,hc.le,box.2,rfl⟩,by omega⟩
  exact ⟨p,rfl,rfl,rfl,if_neg hc.ne',pos,small,if_pos small⟩

/--
id: F4333
from: [I0636, E04540, E04550]
keywords: [secant, positive divisor, conservative upper bound, RMSNorm]

For nonincreasing integral P the product (B+qc)P is concave.
Two endpoint tests suffice for the entire passing side.
-/
theorem secant (B q E p r L U c : ℤ) (hq : 0 ≤ q) (hr : 0 ≤ r)
    (inside : L ≤ c ∧ c ≤ U) (lo : E ≤ (B+q*L)*(p-r*L))
    (hi : E ≤ (B+q*U)*(p-r*U)) : E ≤ (B+q*c)*(p-r*c) := by
  rcases eq_or_lt_of_le (inside.1.trans inside.2) with e | lt
  · have : c=L := by omega
    rwa [this]
  apply le_of_mul_le_mul_left _ (sub_pos.mpr lt)
  have a := mul_le_mul_of_nonneg_left lo (sub_nonneg.mpr inside.2)
  have b := mul_le_mul_of_nonneg_left hi (sub_nonneg.mpr inside.1)
  have z := mul_nonneg (mul_nonneg hq hr) (mul_nonneg (sub_nonneg.mpr lt.le)
    (mul_nonneg (sub_nonneg.mpr inside.1) (sub_nonneg.mpr inside.2)))
  linarith only [a,b,z]

/--
id: F4334
from: [I0636, E04540, E04551]
keywords: [integer tangent, reciprocal, strict predecessor, square completion]

A public comparison of squares suffices for the affine lower bound
on the predecessor quotient. No real arithmetic is used.
-/
theorem tangent (B q E g v c : ℤ) (hq : 0<q) (hv : 0<v)
    (fit : (q*g+v*(B-q))^2 ≤ 4*q*v*(E-1)) :
    (B+q*c-q)*(g-v*c) ≤ E-1 := by
  have s := sq_nonneg (2*v*(B+q*c-q)-(q*g+v*(B-q)))
  have pos : 0 < 4*q*v := by positivity
  apply le_of_mul_le_mul_left _ pos
  linarith only [s,fit]

/--
id: F4335
from: [I0636, F4224, F4333, F4334]
keywords: [conservative cut, exact sign, integer inequalities, empty jump]

The tightened comparisons imply both exact signs. P and G need
only the indicated one-sided approximation.
-/
theorem signs (d a R N C P G V W : ℤ)
    (hd : 0 < d) (ha : 0 < a) (up : eps ≤ d*P) (low : a*G ≤ eps-1)
    (v : 0 ≤ V) (w : 0 ≤ W)
    (hv : d*(R^2-N)-P=2*C+V)
    (hw : V+W=(d-a)*(N+R^2)+G-P) :
    2*d*(d*N+C)-d^2*(N+R^2)+eps ≤ 0 ∧
    0 < 2*a*(d*N+C)-a^2*(N+R^2)+eps := by
  constructor
  · have h := mul_nonneg hd.le v
    linear_combination up + h - d*hv
  · have h := mul_nonneg ha.le w
    have t : 1 ≤ 2*a*(d*N+C)-a^2*(N+R^2)+eps := by
      linarith only [low,h,congrArg (fun x => a*x) hv, congrArg (fun x => a*x) hw]
    omega

/--
id: F4336
from: [I0636, F0058, F4225, F4227, F4332, F4335]
keywords: [integer lift, register bound, conservative slack, folded comparison]

In the regular bands both modular equalities lift with the old
overlapping limbs, including the largest malformed four-word value.
-/
theorem lift (d a R N C P G V W : ℤ)
    (grid : 0<a ∧ a<d ∧ d≤2^32 ∧ d-a≤65535)
    (radius : R=32768 ∨ R=8192) (n : 0 ≤ N ∧ N ≤ 32786^2)
    (c : |C| ≤ 524576*d)
    (p : 0 ≤ P ∧ P ≤ 2^43) (g : 0 ≤ G ∧ G ≤ 2^43)
    (up : eps ≤ d*P) (low : a*G ≤ eps-1)
    (v : quad V) (w : quad W)
    (hv : ((d*(R^2-N)-P:ℤ):Z)=((2*C+V:ℤ):Z))
    (hw : ((V+W:ℤ):Z)=(((d-a)*(N+R^2)+G-P:ℤ):Z)) :
    2*d*(d*N+C)-d^2*(N+R^2)+eps ≤ 0 ∧
    0 < 2*a*(d*N+C)-a^2*(N+R^2)+eps := by
  have rv : 0 ≤ R^2 ∧ R^2 ≤ 32786^2 := by rcases radius with r|r <;> rw [r] <;> decide
  have mul : |d*(R^2-N)| ≤ 2^32*(32786:ℤ)^2 := by
    rw [abs_mul]
    exact mul_le_mul (show |d| ≤ 2^32 by rw [abs_le];omega)
      (show |R^2-N| ≤ (32786:ℤ)^2 by rw [abs_le];omega) (abs_nonneg _) (by decide)
  have sum : 0 ≤ (d-a)*(N+R^2) ∧ (d-a)*(N+R^2) ≤ 65535*(2*32786^2) := by
    refine ⟨mul_nonneg (by omega) (by omega),mul_le_mul grid.2.2.2 ?_ (by omega) (by decide)⟩
    omega
  have u := (four V).2 v
  have y := (four W).2 w
  rw [abs_le] at c mul
  apply signs d a R N C P G V W (by omega) grid.1 up low u.1 y.1
  · exact Parity.no_wrap (M:=2^62+2^60) (p:=RoundTie.P)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) hv
  · exact Parity.no_wrap (M:=2^62+2^60) (p:=RoundTie.P)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) hw

/--
id: F4337
from: [I0636, F3039, F4018, F4022, F4226, F4227, F4228, F4232, F4336]
keywords: [first passing scale, hidden stride, slack proof, exact direction]

The no-jump certificate implies the original first passing rule.
The state and both modular comparisons are required on the same row.
-/
theorem crossing (p : Point) (x h u l : Row) (R P G Q V W : ℤ)
    (band : 0<p.a ∧ p.a<p.d ∧ p.d≤2^32 ∧ p.d-p.a≤65535)
    (r : R=32768 ∨ R=8192) (box : ∀ i, |h i| ≤ 32768)
    (hi : ∀ i, 0 ≤ u i ∧ u i < p.m) (lo : ∀ i, 0 ≤ l i ∧ l i < 65536)
    (state : ∀ i, x i = p.d*h i+p.c*u i+l i-p.d/2)
    (bp : 0 ≤ P ∧ P ≤ 2^43) (bg : 0 ≤ G ∧ G ≤ 2^43)
    (up : eps ≤ p.d*P) (low : p.a*G ≤ eps-1)
    (q : DirectionSlack.pair p.d Q) (v : quad V) (w : quad W)
    (eq : ((energy h+Q:ℤ):Z)=(cap R:Z))
    (hv : ((p.d*(R^2-energy h)-P:ℤ):Z)=((2*dot h (error x h p.d)+V:ℤ):Z))
    (hw : ((V+W:ℤ):Z)=(((p.d-p.a)*(energy h+R^2)+G-P:ℤ):Z)) :
    level x eps R p.d ≤ 0 ∧ ∀ t : Point, t.d < p.d → 0 < level x eps R t.d := by
  have pd : 0 < p.d := by omega
  have hh : code x p.d = h := funext fun i => (RadiusCrossing.nearest _ _ _ pd).mpr
    (RegisteredRow.decode p _ _ _ _ (box i) (hi i) (lo i) (state i)).1
  have e := energyEq h p.d R Q r box q eq
  have n := (two p.d Q).2 q
  have nn : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have nr : energy h ≤ 32786^2 := by unfold cap at e; split at e <;> omega
  have small : R=8192 → energy h ≤ 8209^2 := by
    intro t
    simp [cap,t] at e
    omega
  have c := mixedBound x h p.d pd hh nr
  obtain ⟨pass,fail⟩ := lift p.d p.a R _ _ P G V W band r ⟨nn,nr⟩ c bp bg up low v w hv hw
  exact RegisteredRow.crossing
    ⟨p,x,h,fun _ => 0,u,l,R,energy h,dot h (error x h p.d),0,r,box,hi,lo,state,
      fun _ => by norm_num,⟨nn,nr⟩,small,by omega,by decide,rfl,rfl,
      by simp [changeScore,dot,energy],pass,by simpa using fail⟩

variable {F : Type*} [CommRing F]

/--
id: F4338
from: [I0636, F4235, F4236, E04542]
keywords: [projected constant, margin product, affine stride, mixed moment]

For regular rows move the unknown part of the target into
one additional left product and keep the old cap substitution.
-/
theorem margin (d₀ q R L N C Q V W P G r v i x y b : F) :
    let d := d₀+2*q*i
    let A := P-2*r*i
    let D := G-2*v*i
    let K := x*L+y*(d₀*(R-L)-P)+b*(q*(L+R)+G-P)
    let e := -2*(y*(q*(R-L)+r)+b*(r-v))
    x*N+2*y*C+(x-d*y+q*b)*Q+(y+b)*V+b*W+i*e-K =
      x*(N+Q-L)+y*(2*C+V-d*(R-L+Q)+A)+b*(V+W-q*(L-Q+R)-D+A) := by
  dsimp only
  ring

/--
id: F4339
from: [I0636, F4331, F4338, E04542]
keywords: [stride coefficient, channel contraction, affine mask, state transpose]

The same index i controls all hidden products after separating
the row constant. The deterministic half shift is included.
-/
theorem row (d₀ c₀ b q i h u l a t : F) :
    let d := d₀+2*q*i
    let c := c₀+2*i
    let shift := b+q*i
    a*(d*h+c*u+l-shift)+t*(c*u+l-shift) =
      a*(d₀*h+c₀*u+l-b)+t*(c₀*u+l-b)+i*(2*a*q*h+(a+t)*(2*u-q)) := by
  dsimp only
  ring

/--
id: F4340
from: [I0636, F4339, E04545]
keywords: [time-stage product, final linear relation, early commitment, stride read]

For fixed coefficients and one hidden value per row the additional
product has two linear endpoints. The constant term stays public.
-/
theorem contract {I J : Type*} (s : Finset I) (t : Finset J)
    (c w : I → F) (v f g a b : I → J → F) :
    ∑ i ∈ s, w i * ∑ j ∈ t, (v i j + c i*(a i j*f i j+b i j*g i j)) =
      (∑ i ∈ s, w i * ∑ j ∈ t, v i j) +
      ∑ i ∈ s, c i * (w i * ∑ j ∈ t, (a i j*f i j+b i j*g i j)) := by
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_add_distrib,← mul_sum]
  ring

end Akita.HiddenStride
