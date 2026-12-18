import Akita.InnerScore

/-! I0698. At the two extreme outputs the outer comparison
follows from a global score or an axis bound. -/
namespace Akita.InnerEnds
open NearComparison InnerScore
open RatioDirection (num den cert)
variable {I : Type} [Fintype I]

def room (x N D a b R E : ℤ) :=
  2*|D*x| < (2*R+1)*N ∧ 2*|b*x| ≤ (2*R+1)*a ∧
  (E ≤ 0 → 2*|b*x| < (2*R+1)*a)

/--
id: F4973
from: [I0684, I0696, I0698, F4760, F4893, F4903, E04943, E04945]
keywords: [outer comparison, integral slack, axis estimate, signed endpoint]

The full axis bound gives both outer tests. If a short
comparison can be zero, its error has the required sign.
-/
theorem axis (x N D a b R E : ℤ) (hn : 0<N) (hd : 0<D) (ha : 0<a)
    (hb : 0<b) (hr : 0<R) (eq : E=b*N-a*D) (fit : (2*R-1)*|E|<D)
    (full : |D*x| ≤ R*N) : room x N D a b R E := by
  have ub : D*|b*x| ≤ R*(a*D+E) := by
    rw [abs_mul,abs_of_pos hb]
    rw [abs_mul,abs_of_pos hd] at full
    rw [eq]
    linarith only [mul_le_mul_of_nonneg_left full hb.le]
  have small : R*E<D :=
    lt_of_le_of_lt ((mul_le_mul_of_nonneg_left (le_abs_self E) hr.le).trans
      (mul_le_mul_of_nonneg_right (show R ≤ 2*R-1 by omega) (abs_nonneg E))) fit
  have tight : 2*|b*x| < 2*R*a+2 := by
    apply lt_of_mul_lt_mul_left _ hd.le
    linarith only [ub,small]
  have integ : 2*|b*x| ≤ 2*R*a+1 := by omega
  have one : 1 ≤ a := by omega
  refine ⟨by linarith only [full,hn],by linarith only [integ,one],?_⟩
  intro e
  apply lt_of_mul_lt_mul_left _ hd.le
  linarith only [ub,mul_nonpos_of_nonneg_of_nonpos hr.le e,mul_pos ha hd]

/--
id: F4974
from: [I0684, I0687, I0698, F4967, F4970, E04943, E04945]
keywords: [nonpositive error, axial gain, boundary coordinate, signed product]

At a full-radius coordinate the exact local score bounds the
absolute input. This direction of the argument needs no axis test.
-/
theorem extremum (a b R E x h : ℤ) (ha : 0<a) (ext : |h|=R)
    (ok : edges a E h (b*x-a*h)) (charge : gain a b x h ≤ a*R^2+E) :
    2*R*|b*x| ≤ 2*a*R^2+E := by
  have nn := (mul_nonneg ha.le (excess h).1).trans (margin _ _ _ _ _ ok).1
  unfold gain at nn charge
  have prod : 0 ≤ b*x*h := by linarith only [nn,mul_nonneg ha.le (sq_nonneg h)]
  have t : |b*x| * R=b*x*h := by rw [← ext,← abs_mul,abs_of_nonneg prod]
  have r : h^2=R^2 := by rw [← ext,sq_abs]
  rw [r] at charge
  linarith only [t,charge]

/--
id: F4975
from: [I0684, I0696, I0698, F4894, F4970, F4974, E04943, E04945]
keywords: [signed error, outer threshold, scaled score, direction at radius]

At an extreme short output the full outward cut is automatic.
For nonpositive error the denominator is at least twice R².
For positive error the outer short test already has the right sign.
-/
theorem outer (x N D a b R E : ℤ) (hn : 0<N) (hd : 0<D) (ha : 0<a)
    (hb : 0<b) (hr : 0<R) (eq : E=b*N-a*D) (big : 2*R^2 ≤ D)
    (score : 2*R*|b*x| ≤ 2*a*R^2+E) (short : 2*|b*x| ≤ (2*R+1)*a) :
    room x N D a b R E := by
  have swap : b*|D*x|=D*|b*x| := by
    rw [abs_mul,abs_mul,abs_of_pos hb,abs_of_pos hd]
    ring
  have nonpos (e : E≤0) : |b*x| ≤ R*a := by
    apply le_of_mul_le_mul_left _ hr
    linarith only [score,e]
  refine ⟨?_,short,fun e => by linarith only [nonpos e,ha]⟩
  rcases le_or_gt E 0 with e|e
  · have t : |D*x| ≤ R*N := by
      apply le_of_mul_le_mul_left _ (mul_pos hr hb)
      have u := mul_nonpos_of_nonpos_of_nonneg e (sub_nonneg.mpr big)
      have g := mul_le_mul_of_nonneg_left score hd.le
      rw [eq] at u g
      linarith only [u,g,congrArg (fun z => R*z) swap]
    linarith only [t,hn]
  · apply lt_of_mul_lt_mul_left _ hb.le
    have g := mul_pos (show 0<2*R+1 by omega) e
    rw [eq] at g
    linarith only [g,mul_le_mul_of_nonneg_left short hd.le,swap]

/--
id: F4976
from: [I0684, I0698, F4754, F4970, F4974, F4975, E04945]
keywords: [raw short cells, extreme direction, two moments, automatic outer tests]

Use a single short comparison and all the remaining score
contributions to certify the otherwise untested outer edge.
-/
theorem raw (x h : I → ℤ) (a b R E : ℤ) (hn : 0<num x h) (ha : 0<a)
    (hb : 0<b) (hr : 0<R) (eq : E=b*num x h-a*den R h)
    (all : cells x h a b E) (i : I) (ext : |h i|=R) :
    room (x i) (num x h) (den R h) a b R E := by
  have hd := RatioDirection.positive R h hr
  have enough : 2*R^2 ≤ den R h := by
    have one : (h i)^2 ≤ RatioDirection.norm h :=
      Finset.single_le_sum (f:=fun j => (h j)^2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
    rw [← sq_abs,ext] at one
    unfold den
    linarith only [one]
  have ed := all i
  apply outer _ _ _ _ _ _ _ hn hd ha hb hr eq enough
    (extremum a b R E _ _ ha ext ed (single x h a b R E ha eq all i).1)
  unfold edges at ed
  have s : |a*h i|=a*R := by rw [abs_mul,abs_of_pos ha,ext]
  have c := abs_le.mp s.le
  rw [show (2*R+1)*a=2*(a*R)+a by ring,
    show 2*|b*x i|=|2*(b*x i)| by rw [abs_mul (2:ℤ) (b*x i),abs_of_pos (by decide : (0:ℤ)<2)],abs_le]
  omega

/--
id: F4977
from: [I0446, I0696, I0698, F3039, F4893, F4894, F4903, F4973, F4976, E04941, E04945]
keywords: [inner threshold, outer edge, direction radius, exact tie transfer]

The only comparisons needing the short error test have odd
threshold magnitude at most 2R−1. Both signs include h=0.
-/
theorem transfer (x h N D a b R E : ℤ) (hn : 0<N) (hb : 0<b) (hr : 0<R)
    (eq : E=b*N-a*D) (cap : |h| ≤ R) (fit : (2*R-1)*|E|<D)
    (out : |h|=R → room x N D a b R E) :
    RadiusCrossing.rn (D*x) N=h ↔ edges a E h (b*x-a*h) := by
  have t := abs_le.mp cap
  have clear (ext : |h|=R) :
      -(2*R+1)*N < 2*D*x ∧ 2*D*x < (2*R+1)*N ∧
      (-(2*R+1)*a < 2*b*x ∨ -(2*R+1)*a = 2*b*x ∧ 0<E) ∧
      (2*b*x < (2*R+1)*a ∨ 2*b*x = (2*R+1)*a ∧ 0<E) := by
    obtain ⟨f,s,u⟩ := out ext
    have q : ∀ y : ℤ, 2*|y|=|2*y| := by
      intro y; rw [abs_mul,abs_of_pos (by decide : (0:ℤ)<2)]
    rw [q,abs_lt] at f
    rw [q,abs_le] at s
    simp only [q,abs_lt] at u
    rw [mul_assoc,mul_assoc (2:ℤ) b,neg_mul,neg_mul]
    by_cases z : E≤0
    · have := u z
      omega
    · omega
  have low : 0 ≤ 2*D*x-N*(2*h-1) ↔
      0 < 2*b*x-a*(2*h-1) ∨ 2*b*x-a*(2*h-1)=0 ∧ E*(2*h-1) ≤ 0 := by
    by_cases l : h= -R
    · have c := clear (by rw [l,abs_neg,abs_of_pos hr])
      rw [(NearTable.bits E h).1,l,show N*(2*(-R)-1)=-(2*R+1)*N by ring,
        show a*(2*(-R)-1)=-(2*R+1)*a by ring]
      omega
    exact (compare x _ N D a b E _ hb eq (abs_le.mpr (by omega)) fit).1
  have high : 2*D*x-N*(2*h+1) < 0 ↔
      2*b*x-a*(2*h+1)<0 ∨ 2*b*x-a*(2*h+1)=0 ∧ 0<E*(2*h+1) := by
    by_cases l : h=R
    · have c := clear (by rw [l,abs_of_pos hr])
      rw [(NearTable.bits E h).2,l,show N*(2*R+1)=(2*R+1)*N by ring,
        show a*(2*R+1)=(2*R+1)*a by ring]
      omega
    exact (compare x _ N D a b E _ hb eq (abs_le.mpr (by omega)) fit).2
  rw [RadiusCrossing.nearest _ _ _ hn]
  rw [show 2*D*x-N*(2*h-1)=2*(D*x-N*h)+N by ring,
    show 2*b*x-a*(2*h-1)=2*(b*x-a*h)+a by ring] at low
  rw [show 2*D*x-N*(2*h+1)=2*(D*x-N*h)-N by ring,
    show 2*b*x-a*(2*h+1)=2*(b*x-a*h)-a by ring] at high
  unfold edges
  omega

end Akita.InnerEnds
