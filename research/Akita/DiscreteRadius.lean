import Akita.WideGram

/-! I0521. Select one divisor from a discrete quadratic envelope.
At the smaller divisor a witness need only give a strict lower bound. -/
namespace Akita.DiscreteRadius
open Finset LowEnergy Residue
open RadiusCrossing (rn nearest)

def error (x h : Row) (d : ℤ) (i : Fin 1024) := x i-d*h i
def dot (x y : Row) := ∑ i, x i*y i
def code (x : Row) (d : ℤ) (i : Fin 1024) := rn (x i) d
def score (x h : Row) (E R d : ℤ) :=
  energy x+E-d^2*R^2-energy (error x h d)
def level (x : Row) (E R d : ℤ) := score x (code x d) E R d

/--
id: F3498
from: [I0521, F3039, E03664, E03668]
keywords: [nearest integer, squared error, signed rounding, half tie]

Ties go upward. The selected integer always minimizes squared error.
-/
theorem best (x d h : ℤ) (hd : 0 < d) :
    (x-d*rn x d)^2 ≤ (x-d*h)^2 := by
  have z := (nearest x d _ hd).mp rfl
  rcases lt_trichotomy h (rn x d) with lt|eq|gt
  · have a := mul_le_mul_of_nonneg_left (show h+1 ≤ rn x d by omega) hd.le
    have b : |x-d*rn x d| ≤ |x-d*h| := by
      rw [abs_le]
      have := le_abs_self (x-d*h)
      constructor <;> linarith only [hd,a,z.1,this]
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) b 2
  · rw [eq]
  · have a := mul_le_mul_of_nonneg_left (show rn x d+1 ≤ h by omega) hd.le
    have b : |x-d*rn x d| ≤ |x-d*h| := by
      rw [abs_le]
      have := neg_le_abs (x-d*h)
      constructor <;> linarith only [hd,a,z.2,this]
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) b 2

/--
id: F3499
from: [I0521, F3498, E03668]
keywords: [quadratic envelope, lower witness, score, nearest vector]

The rounded code computes the true maximum over all integer vectors.
-/
theorem largest (x h : Row) (E R d : ℤ) (hd : 0 < d) :
    score x h E R d ≤ level x E R d := by
  exact sub_le_sub_left (sum_le_sum fun i _ => best (x i) d (h i) hd) _

/--
id: F3500
from: [I0521, F3490, E03668]
keywords: [mixed moment, discrete radius, energy, predecessor test]

Two ordinary moments computed at d give the score at every a.
-/
theorem moments (x h : Row) (E R a d : ℤ) :
    score x h E R a =
      2*a*(d*energy h+dot h (error x h d))-a^2*(energy h+R^2)+E := by
  have e : energy x-energy (error x h a) =
      2*a*(d*energy h+dot h (error x h d))-a^2*energy h := by
    simp only [energy,dot,error,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  unfold score
  linear_combination e

/--
id: F3501
from: [I0521, F3500, E03664, E03668]
keywords: [strict scale, unique crossing, residual quantization, discrete envelope]

The scaled score strictly decreases at every fixed code, including
the zero code. A stabilizer need only be a nonnegative integer energy.
-/
theorem decreases (x h : Row) (E R a d : ℤ) (he : 0 ≤ E) (hr : 0 < R)
    (ha : 0 < a) (ad : a < d) :
    a*score x h E R d < d*score x h E R a := by
  rw [moments _ _ _ _ d 0,moments _ _ _ _ a 0]
  have en : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have hd := ha.trans ad
  have p : 0 < (d-a)*(a*d*(energy h+R^2)+E) :=
    mul_pos (sub_pos.mpr ad) (add_pos_of_pos_of_nonneg (mul_pos (mul_pos ha hd)
      (add_pos_of_nonneg_of_pos en (pow_pos hr 2))) he)
  linarith only [p]

def test (x : Row) (E R a d : ℤ) :=
  level x E R d ≤ 0 ∧ ∃ h, 0 < score x h E R a

/--
id: F3502
from: [I0521, F3499, F3501, E03664, E03668]
keywords: [adjacent threshold, arbitrary lower witness, first passing divisor]

Any passing witness at a rules out every positive scale up to a.
An ordinary adjacent crossing always has such a witness.
-/
theorem first (x : Row) (E R a d : ℤ) (he : 0 ≤ E) (hr : 0 < R)
    (ha : 0 < a) :
    test x E R a d ↔ level x E R d ≤ 0 ∧
      ∀ t : ℤ, 0 < t → t ≤ a → 0 < level x E R t := by
  constructor
  · rintro ⟨ok,h,p⟩
    refine ⟨ok,fun t ht ta => ?_⟩
    apply lt_of_lt_of_le _ (largest x h E R t ht)
    rcases ta.eq_or_lt with rfl|lt
    · exact p
    have good := (mul_pos ht p).trans (decreases x h E R t a he hr ht lt)
    exact pos_of_mul_pos_right good ha.le
  · rintro ⟨ok,p⟩
    exact ⟨ok,code x a,p a ha le_rfl⟩

/--
id: F3503
from: [I0521, F3502, E03668, E03671]
keywords: [sparse correction, integer witness, predecessor, exceptional direction]

A public change vector needs only one linear read of the input and code.
-/
theorem improve (x h j : Row) (E R a : ℤ) :
    score x (fun i => h i+j i) E R a =
      score x h E R a + a*(2*dot j (error x h a)-a*energy j) := by
  have e : energy (error x h a)-energy (error x (fun i => h i+j i) a) =
      a*(2*dot j (error x h a)-a*energy j) := by
    simp only [energy,dot,error,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  unfold score
  linear_combination e

/--
id: F3504
from: [I0521, F3039, E03668, E03669]
keywords: [rounding loss, 1024 channels, upper radius, squared error]

The score loses at most one quarter of a squared unit per coordinate.
-/
theorem loss (x : Row) (d : ℤ) (hd : 0 < d) :
    energy (error x (code x d) d) ≤ 256*d^2 := by
  have bound (i : Fin 1024) : 4*error x (code x d) d i ^ 2 ≤ d^2 := by
    have t := (nearest (x i) d _ hd).mp rfl
    have u : |2*error x (code x d) d i| ≤ d := by
      rw [abs_le]
      exact ⟨t.1,t.2.le⟩
    have v := pow_le_pow_left₀ (abs_nonneg _) u 2
    rw [sq_abs] at v
    linarith only [v]
  have s := sum_le_sum (s:=univ) fun i _ => bound i
  rw [← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at s
  norm_num at s
  unfold energy
  linarith only [s]

/--
id: F3505
from: [I0521, F3502, F3504, E03668, E03669]
keywords: [bracket, real radial scale, discrete normalization, energy threshold]

Strict positivity on the predecessor and a passing maximum leave a
narrow two-sided bracket, even with nonzero stabilizer energy.
-/
theorem bracket (x : Row) (E R a d : ℤ) (hd : 0 < d) (t : test x E R a d) :
    a^2*R^2 < energy x+E ∧ energy x+E ≤ d^2*(R^2+256) := by
  obtain ⟨u,h,p⟩ := t
  unfold level score at u
  unfold score at p
  have b : 0 ≤ energy (error x h a) := sum_nonneg fun _ _ => sq_nonneg _
  exact ⟨by linarith only [b,p],by linarith only [u,loss x d hd]⟩

/--
id: F3506
from: [I0521, F0544, F3197, F3500, F3504, E03668]
keywords: [signed moment, modular lift, 116-bit budget, mixed product]

The decoded radius can have 58 bits while the mixed moment still has
a unique signed representative in the base field.
-/
theorem mixed (x : Row) (d m : ℤ) (hd : 0 < d)
    (budget : d^2*energy (code x d) ≤ 2^116) (bm : |m| ≤ 2^62)
    (eq : (dot (code x d) (error x (code x d) d) : ZMod RoundTie.P) =
      (m : ZMod RoundTie.P)) :
    dot (code x d) (error x (code x d) d) = m := by
  let h := code x d
  let r := error x h d
  have en : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have sq : dot h r ^ 2 ≤ (2^62)^2 := by
    calc
      _ ≤ energy h*energy r := sum_mul_sq_le_sq_mul_sq univ h r
      _ ≤ energy h*(256*d^2) := mul_le_mul_of_nonneg_left (loss x d hd) en
      _ = 256*(d^2*energy h) := by ring
      _ ≤ 256*2^116 := mul_le_mul_of_nonneg_left budget (by decide)
      _ = (2^62)^2 := by norm_num
  have b : |dot h r| ≤ 2^62 := by
    rw [abs_le]
    constructor <;> nlinarith only [sq]
  have ok := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ bm b
    (by norm_num [RoundTie.P]) (by simpa using eq)
  simpa [h,r] using ok

/--
id: F3507
from: [I0521, F3197, F3410, F3496, E03668, E03672]
keywords: [fine residual, direct lift, decoded skip, no cross term]

Bound the actual update independently. For short enough decoded skips
the update comparison needs no adjacent inner product. Both the code
and the exact prefix give a valid cap for the next step.
-/
theorem lift (x h y n : Row) (d : ℤ) (hd : 0 < d) (top : d ≤ 2^48)
    (budget : d^2*energy h ≤ 2^116)
    (rounded : ∀ j, -d ≤ 2*error x h d j ∧ 2*error x h d j < d)
    (by' : ∀ j, |y j| ≤ 2^59) (bn : ∀ j, |n j| ≤ 2^63)
    (eq : ∀ j, (n j : ZMod RoundTie.P) = ((x j-y j : ℤ) : ZMod RoundTie.P)) :
    ∀ j, x j = y j+n j ∧ code x d j = h j ∧ |d*h j| ≤ 2^58 ∧ |x j| ≤ 2^59 := by
  intro j
  have s : (h j)^2 ≤ energy h :=
    single_le_sum (f:=fun i => (h i)^2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have a : |d*h j| ≤ 2^58 := by
    have sq : (d*h j)^2 ≤ 2^116 := by
      rw [mul_pow]
      exact (mul_le_mul_of_nonneg_left s (sq_nonneg d)).trans budget
    rw [abs_le]
    constructor <;> nlinarith only [sq]
  have e := rounded j
  have t : |x j-y j| ≤ 2^60 := by
    have b := by' j
    unfold error at e
    rw [abs_le] at b a ⊢
    omega
  have z := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ t (bn j)
    (by norm_num [RoundTie.P]) (by simpa using eq j)
  simp only [Nat.cast_one,one_mul] at z
  refine ⟨by omega,(nearest (x j) d _ hd).mpr e,a,?_⟩
  unfold error at e
  rw [abs_le] at a ⊢
  omega

/--
id: F3508
from: [I0521, F3502, F3503, E03671]
keywords: [same code, counterexample, exceptional row, nearest integer]

With only one nonzero channel the predecessor can need a changed code.
-/
theorem exception :
    let a : ℤ := 155533
    let d : ℤ := 155536
    let R : ℤ := 32768
    let x := a*R+1
    let v := fun t h => x^2-t^2*R^2-(x-t*h)^2
    rn x d = R-1 ∧ rn x a = R ∧ v d (R-1) ≤ 0 ∧ v a (R-1) < 0 ∧ 0 < v a R := by
  decide

end Akita.DiscreteRadius
