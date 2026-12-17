import Akita.SparseDirection

/-! I0608 and I0609. Lift the *virtual* input to a direction, then its
three short moments. No estimate using its proposed normalization is
permitted as the initial bound on the true integer input. -/
namespace Akita.WideDirection
open Finset SquaredRadius
open RegisteredRow (Point grid adjacent)
open RadiusCrossing (rn nearest)
variable {n : ℕ}
abbrev Z := ZMod RoundTie.P

def change (x h j : Vec n) (a : ℤ) := 2*dot j (err x h a)-a*energy j

/--
id: F4099
from: [I0608, I0609, F3197, F3039, F4016]
keywords: [virtual numerator, modular lift, signed carry, nearest quotient, direction]

An independent bound on the true input and the short signed plane
with one carry already force the exact integer equation. The two
remainder coordinates can overlap.
-/
theorem coordinate (p : Point) (x h u l : ℤ) (source : |x| ≤ 2^62) (short : |h| ≤ 98304)
    (upper : 0 ≤ u ∧ u < p.m) (lo : 0 ≤ l ∧ l < 65536)
    (eq : (x:Z) = ((p.d*h+p.c*u+l-p.d/2 : ℤ):Z)) :
    rn x p.d = h ∧ x = p.d*h+p.c*u+l-p.d/2 ∧ |x| < 2^57 := by
  obtain ⟨pd,top,_,_,_,_,cp,_⟩ := grid p
  have pos := mul_nonneg cp upper.1
  have mx := mul_le_mul_of_nonneg_left (show u ≤ p.m-1 by omega) cp
  have recov : p.d = 65536+p.c*(p.m-1) := by
    rw [Point.d,RadiusLadder.valueAt,mul_comm p.c]
  have prod : |p.d*h| ≤ p.d*98304 := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ p.d by omega)]
    exact mul_le_mul_of_nonneg_left short (by omega)
  rw [abs_le] at prod
  have mag : |p.d*h+p.c*u+l-p.d/2| < 2^57 := by rw [abs_lt]; omega
  have plain : x = p.d*h+p.c*u+l-p.d/2 := by
    have e := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ mag.le source
      (by norm_num [RoundTie.P]) (by simpa using eq)
    simpa using e
  exact ⟨(nearest x p.d h (by omega)).mpr (by omega),plain,by rwa [plain]⟩

/--
id: F4100
from: [I0608, F3197]
keywords: [energy lift, integer cap, centered moment, preliminary estimate]

Recover the norm using a loose absolute bound. Only then spend
its checked 32-bit cap on the first absolute moment.
-/
theorem norm (h : Vec n) (s : ℤ) (width : n ≤ 2560)
    (short : ∀ i, |h i| ≤ 98304) (cap : 0 ≤ s ∧ s ≤ 2^32)
    (eq : (energy h:Z) = (s:Z)) : energy h = s ∧ l1 h < 2^22 := by
  have sz : (n:ℤ) ≤ 2560 := by omega
  have raw : |energy h| ≤ 2^45 := by
    have pos : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
    rw [abs_of_nonneg pos]
    have b : energy h ≤ ∑ _i : Fin n, (98304:ℤ)^2 := by
      refine sum_le_sum fun i _ => ?_
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (short i) 2
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at b
    omega
  have e : energy h = s := by
    have u := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _
      (show |s| ≤ 2^32 by rw [abs_of_nonneg cap.1]; exact cap.2) raw
      (by norm_num [RoundTie.P]) (by simpa using eq)
    simpa using u
  have each (i : Fin n) : 2048*|h i| ≤ (h i)^2+1024^2 := by
    linarith only [sq_nonneg (|h i|-1024),sq_abs (h i)]
  have b := sum_le_sum (s:=univ) fun i _ => each i
  rw [← mul_sum,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at b
  exact ⟨e,by unfold energy at e;unfold l1;omega⟩

/--
id: F4101
from: [I0608, F3039]
keywords: [mixed moment, signed lift, nearest integer, uniform dimensions]

The verified first moment suffices even at the largest permitted
divisor. This bound is independent of the raw row energy.
-/
theorem mixed (x h : Vec n) (d : ℤ) (pd : 0 < d) (dd : d < 2^40)
    (near : SquaredRadius.round x d = h) (lim : l1 h < 2^22) :
    |dot h (err x h d)| < 2^61 := by
  calc
    _ ≤ ∑ i, |h i*err x h d i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |h i| * 2^39 := by
      refine sum_le_sum fun i _ => ?_
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      have t := (nearest (x i) d _ pd).mp (congrFun near i)
      unfold err
      rw [abs_le]
      omega
    _ < _ := by rw [← sum_mul];unfold l1 at lim;omega

/--
id: F4102
from: [I0608, F3039, F4016]
keywords: [predecessor witness, bounded improvement, signed carry, unsampled positions]

Account for every jump, even on a dense support. The claimed
improvement must still be checked in the field.
-/
theorem delta (p : Point) (x h j : Vec n) (width : n ≤ 2560)
    (hb : ∀ i, |h i| ≤ 98304) (jb : ∀ i, |j i| ≤ 4)
    (near : SquaredRadius.round x p.d = h) : |change x h j p.a| ≤ 2^59 := by
  obtain ⟨pd,top,pa,lt,g,_,_,_⟩ := grid p
  unfold change dot energy
  rw [mul_sum,mul_sum,← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  refine le_trans (b := ∑ _ : Fin n, (2:ℤ)^47) (sum_le_sum ?_) (by
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul];omega)
  intro i _
  have r := (nearest (x i) p.d _ (by omega)).mp (congrFun near i)
  have e : |(p.d-p.a)*h i| ≤ 2^25*98304 := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ p.d-p.a by omega)]
    exact mul_le_mul g (hb i) (abs_nonneg _) (by decide)
  have top' : |err x h p.a i| ≤ 2^42 := by
    rw [show err x h p.a i = x i-p.d*h i+(p.d-p.a)*h i by unfold err;ring]
    refine (abs_add_le _ _).trans ?_
    have a : |x i-p.d*h i| ≤ 2^39 := by rw [abs_le]; omega
    omega
  have e1 : |j i * err x h p.a i| ≤ 4*2^42 := by
    rw [abs_mul]
    exact mul_le_mul (jb i) top' (abs_nonneg _) (by decide)
  have e2 : |p.a*(j i)^2| ≤ 2^40*16 := by
    rw [abs_mul,abs_of_nonneg pa,abs_pow]
    exact mul_le_mul (by omega) (pow_le_pow_left₀ (abs_nonneg _) (jb i) 2)
      (sq_nonneg _) (by decide)
  rw [abs_le] at e1 e2 ⊢
  omega

/--
id: F4103
from: [I0608]
keywords: [predecessor score, difference witness, quadratic update]

The lower test only needs the change relative to the already
bound direction. Its witness need not be the nearest predecessor.
-/
theorem improve (x h j : Vec n) (E A a : ℤ) :
    score x (fun i => h i+j i) E A a = score x h E A a + a*change x h j a := by
  have e : energy (err x h a)-energy (err x (fun i => h i+j i) a) =
      a*(2*dot j (err x h a)-a*energy j) := by
    simp only [dot,energy,err,← sum_sub_distrib,mul_sum]
    exact sum_congr rfl fun i _ => by ring
  unfold score change
  linear_combination e

structure Certificate (n : ℕ) where
  p : Point
  x : Vec n
  h : Vec n
  j : Vec n
  u : Vec n
  l : Vec n
  E : ℤ
  A : ℤ
  s : ℤ
  m : ℤ
  z : ℤ
  width : n ≤ 2560
  stabilizer : 0 < E
  radius : 0 < A
  source : ∀ i, |x i| ≤ 2^62
  signed : ∀ i, |h i| ≤ 98304
  jumps : ∀ i, |j i| ≤ 4
  upper : ∀ i, 0 ≤ u i ∧ u i < p.m
  lower : ∀ i, 0 ≤ l i ∧ l i < 65536
  state : ∀ i, (x i : Z) = ((p.d*h i+p.c*u i+l i-p.d/2 : ℤ):Z)
  normCap : 0 ≤ s ∧ s ≤ 2^32
  crossCap : |m| < 2^61
  changeCap : |z| ≤ 2^59
  normEq : (energy h : Z) = (s:Z)
  crossEq : (dot h (err x h p.d) : Z) = (m:Z)
  changeEq : (change x h j p.a : Z) = (z:Z)
  passing : 2*p.d*(p.d*s+m)-p.d^2*(s+A)+E ≤ 0
  prior : p.a = 0 ∨ 0 < 2*p.a*(p.d*s+m)-p.a^2*(s+A)+E+p.a*z

/--
id: F4104
from: [I0608, I0609, F3197, F4016, F4017, F4085, F4086, F4099, F4100, F4101, F4102, F4103]
keywords: [modular certificate, exact discrete direction, virtual input, first passing scale]

The modular certificate determines the first passing grid value
and every quotient. All checked moments are integer equalities.
There is no predecessor test at the bottom.
-/
theorem exactDirection (r : Certificate n) :
    SquaredRadius.round r.x r.p.d = r.h ∧ energy r.h = r.s ∧
    dot r.h (err r.x r.h r.p.d) = r.m ∧ change r.x r.h r.j r.p.a = r.z ∧
    level r.x r.E r.A r.p.d ≤ 0 ∧ ∀ t : Point, t.d < r.p.d → 0 < level r.x r.E r.A t.d := by
  have g := grid r.p
  have h : SquaredRadius.round r.x r.p.d = r.h := funext fun i =>
    (coordinate r.p _ _ _ _ (r.source i) (r.signed i) (r.upper i) (r.lower i) (r.state i)).1
  obtain ⟨s,small⟩ := norm r.h r.s r.width r.signed r.normCap r.normEq
  have m : dot r.h (err r.x r.h r.p.d) = r.m := by
    have lim := mixed r.x r.h r.p.d (by omega) (by omega) h small
    have t := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ r.crossCap.le lim.le
      (by norm_num [RoundTie.P]) (by simpa using r.crossEq)
    simpa using t
  have z : change r.x r.h r.j r.p.a = r.z := by
    have lim := delta r.p r.x r.h r.j r.width r.signed r.jumps h
    have t := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ r.changeCap lim
      (by norm_num [RoundTie.P]) (by simpa using r.changeEq)
    simpa using t
  have ok : level r.x r.E r.A r.p.d ≤ 0 := by
    unfold level
    rw [h,centered _ _ _ _ _ r.p.d,s,m]
    exact r.passing
  refine ⟨h,s,m,z,ok,fun t lt => ?_⟩
  have adj := adjacent r.p t lt
  have gt := grid t
  have pa : 0 < r.p.a := by omega
  have prev : 0 < score r.x (fun i => r.h i+r.j i) r.E r.A r.p.a := by
    rw [improve,centered _ _ _ _ _ r.p.d,s,m]
    unfold change at z
    unfold change
    rw [z]
    exact r.prior.resolve_left (by omega)
  exact (first r.x r.E r.A r.p.a r.p.d r.stabilizer.le r.radius pa ⟨ok,_,prev⟩).2
    t.d (by omega) adj

/--
id: F4105
from: [I0608, I0609, F4104]
keywords: [unique code, grid choice, equivalent witness, hidden state]

Any two certificates for the same input, stabilizer and squared
radius agree on the divisor and direction, even at digit overlaps.
-/
theorem unique (a b : Certificate n) (same : a.x = b.x) (rad : a.A = b.A) (ep : a.E = b.E) :
    a.p.d = b.p.d ∧ a.h = b.h := by
  have pa := (exactDirection a).2.2.2.2
  have pb := (exactDirection b).2.2.2.2
  rw [same,rad,ep] at pa
  have e : a.p.d = b.p.d :=
    le_antisymm (le_of_not_gt (fun h => (not_lt_of_ge pb.1) (pa.2 _ h)))
      (le_of_not_gt (fun h => (not_lt_of_ge pa.1) (pb.2 _ h)))
  refine ⟨e,?_⟩
  rw [← (exactDirection a).1, ← (exactDirection b).1,same,e]

end Akita.WideDirection
