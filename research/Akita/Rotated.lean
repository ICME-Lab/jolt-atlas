import Akita.ScoreBridge
import Mathlib.Algebra.Ring.Int.Parity
import Mathlib.Tactic.LinearCombination

/-! I0110. Eliminate the normalized quotient, keeping both roundings.
Multiplication by a fixed Gaussian integer is the Q4 rotation before
division. Only the factor over 2 constrains the division by 2^n. -/

namespace Akita.Rotated
open RoundTie

abbrev Pair := ℤ × ℤ
def rot (a u : Pair) : Pair := (a.1*u.1 - a.2*u.2, a.2*u.1 + a.1*u.2)
def sm (s : ℤ) (u : Pair) : Pair := (s*u.1,s*u.2)
def sq (u : Pair) := u.1^2 + u.2^2
def bar (a : Pair) : Pair := (a.1,-a.2)
def image (f x : Pair) := ∃ y, x = rot f y

private theorem assoc (a b x : Pair) : rot (rot a b) x = rot a (rot b x) := by
  apply Prod.ext <;> simp only [rot] <;> ring

private theorem commute (a : Pair) (s : ℤ) (x : Pair) :
    rot a (sm s x) = sm s (rot a x) := by
  apply Prod.ext <;> simp only [rot,sm] <;> ring

private theorem invert (a u : Pair) : rot (bar a) (rot a u) = sm (sq a) u := by
  apply Prod.ext <;> simp only [rot,sm,bar,sq] <;> ring

private theorem cancel {s : ℤ} (hs : s ≠ 0) {x y : Pair} (eq : sm s x = sm s y) :
    x = y := by
  exact Prod.ext (mul_left_cancel₀ hs (congrArg Prod.fst eq))
    (mul_left_cancel₀ hs (congrArg Prod.snd eq))

private theorem strip (m : ℤ) (odd : Odd m) (n : ℕ) (x y : ℤ)
    (eq : m*x = 2^n*y) : ∃ z : ℤ, x = 2^n*z := by
  induction n generalizing x with
  | zero => exact ⟨x, by simp⟩
  | succ n ih =>
    obtain ⟨t,ht⟩ := odd.exists_bit1
    let w := (2:ℤ)^n*y - t*x
    have hw : x = 2*w := by
      dsimp [w]
      rw [ht,pow_succ] at eq
      linear_combination eq
    have h : m*w = 2^n*y := by
      rw [hw,pow_succ] at eq
      apply mul_left_cancel₀ (show (2:ℤ) ≠ 0 by decide)
      linear_combination eq
    obtain ⟨z,hz⟩ := ih w h
    exact ⟨z,by rw [hw,hz,pow_succ]; ring⟩

/--
id: F0337
from: [I0109, I0110, F0331]
keywords: [RoPE, Gaussian integers, odd norm divisibility]

An odd norm lets both coordinates divide by the power of two
without assigning a new integer witness for either quotient. -/
theorem oddLift (n : ℕ) (a u v : Pair) (odd : Odd (sq a))
    (eq : rot a u = sm (2^n) v) : ∃ y, u = sm (2^n) y := by
  have h := congrArg (rot (bar a)) eq
  rw [invert,commute] at h
  obtain ⟨x,hx⟩ := strip _ odd n u.1 (rot (bar a) v).1 (congrArg Prod.fst h)
  obtain ⟨y,hy⟩ := strip _ odd n u.2 (rot (bar a) v).2 (congrArg Prod.snd h)
  exact ⟨(x,y),Prod.ext hx hy⟩

/--
id: F0338
from: [I0110, F0337]
keywords: [RoPE, Gaussian integers, quotient elimination]

After factoring the rotation as f times a of odd norm,
one composed equation and one image constraint are necessary
and sufficient to authenticate the missing intermediate. -/
theorem eliminate (n : ℕ) (f a u h : Pair) (hf : sq f ≠ 0) (odd : Odd (sq a)) :
    (rot (rot f a) u = sm (2^n) h ∧ image f h) ↔
    ∃ y, u = sm (2^n) y ∧ h = rot (rot f a) y := by
  constructor
  · rintro ⟨eq,m,hm⟩
    have h' := congrArg (rot (bar f)) eq
    rw [assoc,invert,hm,← commute f (2^n) m,invert] at h'
    obtain ⟨y,hy⟩ := oddLift n a u m odd (cancel hf h')
    refine ⟨y,hy,?_⟩
    rw [hy,commute] at eq
    exact (cancel (by positivity) eq).symm
  · rintro ⟨y,hy,hh⟩
    exact ⟨by rw [hy,commute,hh],rot a y,by rw [hh,assoc]⟩

/--
id: F0339
from: [I0110, F0337]
keywords: [RoPE, Gaussian integers, opposite parity]

Removing a real power of two suffices for opposite parities. -/
theorem mixed (a b : ℤ) (h : a%2 ≠ b%2) : Odd (sq (a,b)) := by
  rw [Int.odd_iff]
  simp only [sq,pow_two]
  rw [Int.add_emod,Int.mul_emod,Int.mul_emod b]
  rcases Int.emod_two_eq_zero_or_one a with ha | ha <;>
    rcases Int.emod_two_eq_zero_or_one b with hb | hb <;> simp_all

/--
id: F0340
from: [I0110, F0339]
keywords: [RoPE, Gaussian integers, factorization]

Two odd coordinates need exactly one more factor, 1+i. -/
theorem split (a b : ℤ) (ha : a%2 = 1) (hb : b%2 = 1) :
    ∃ g, (a,b) = rot (1,1) g ∧ Odd (sq g) := by
  refine ⟨((a+b)/2,(b-a)/2),?_,mixed _ _ (by omega)⟩
  apply Prod.ext <;> simp only [rot,one_mul] <;> omega

/--
id: F0341
from: [I0110, F0340]
keywords: [RoPE, Gaussian integers, low-bit parity]

Multiples of p(1+i) have a shared low bit once p is removed. -/
theorem paired (p x y : ℤ) (hp : p ≠ 0) :
    image (p,p) (p*x,p*y) ↔ x%2 = y%2 := by
  constructor
  · rintro ⟨⟨a,b⟩,eq⟩
    have h : x = a-b := mul_left_cancel₀ hp
      (show p*x = p*(a-b) by rw [mul_sub]; exact congrArg Prod.fst eq)
    have k : y = a+b := mul_left_cancel₀ hp
      (show p*y = p*(a+b) by rw [mul_add]; exact congrArg Prod.snd eq)
    omega
  · intro h
    have h₁ : x = (x+y)/2 - (y-x)/2 := by omega
    have h₂ : y = (y-x)/2 + (x+y)/2 := by omega
    refine ⟨((x+y)/2,(y-x)/2),Prod.ext ?_ ?_⟩
    · simp only [rot,← mul_sub]
      exact congrArg (p*·) h₁
    · simp only [rot,← mul_add]
      rw [add_comm ((x+y)/2)]
      exact congrArg (p*·) h₂

/--
id: F0342
from: [I0110, F0338, F0341]
keywords: [RoPE, Gaussian integers, four low bits]

The low four bits suffice when f divides 16. Thus only the
centered rotation remainders need the image condition. -/
theorem low (f z t : Pair) (div : image f (16,0)) :
    image f (sm 16 z + t) ↔ image f t := by
  obtain ⟨u,hu⟩ := div
  have zf : sm 16 z = rot f (rot u z) := by
    rw [← assoc,← hu]
    simp [sm,rot]
  rw [zf]
  have dist (a b : Pair) : rot f (a+b) = rot f a + rot f b := by
    apply Prod.ext <;> simp [rot] <;> ring
  constructor
  · rintro ⟨w,hw⟩
    refine ⟨w-rot u z,?_⟩
    apply add_left_cancel (a := rot f (rot u z))
    rw [hw,← dist,add_sub_cancel]
  · rintro ⟨w,hw⟩
    exact ⟨rot u z + w,by rw [dist,hw]⟩

/--
id: F0343
from: [I0109, I0110, F0331, F0342]
keywords: [RoPE, Gaussian integers, missing divisibility counterexample]

Without the low-bit condition, the composed equation can accept
a half integer at the identity rotation, with a legal final remainder. -/
theorem missing :
    rot (16,0) (2^23,0) = sm (2^24) (8,0) ∧
    (8,0) = sm 16 (1,0) + (-8,0) ∧
    ¬ ∃ y, ((2^23,0) : Pair) = sm (2^24) y := by
  refine ⟨by decide,by decide,?_⟩
  rintro ⟨y,hy⟩
  have h := congrArg Prod.fst hy
  simp only [sm] at h
  omega

/--
id: F0344
from: [I0109, I0110, F0332, F0333]
keywords: [RMSNorm, RoPE, integer rounding, numerator magnitude bound]

The exact RMS relation gives a tighter bound than treating
normalization scale and input magnitude as independent. -/
theorem numerator (x u root s g r : ℤ) (hu : x^2 ≤ u) (cap : u ≤ 2^53)
    (positive : 0 ≤ root) (lo : root^2 ≤ 32*u + 4295)
    (hi : 32*u + 4295 < (root+1)^2) (hs : 0 ≤ s)
    (limit : 2*root*s ≤ 2^31 + root) (hg : |g| ≤ 98816) (hr : 0 ≤ r ∧ r < 2^24) :
    |x*g*s + 2^23 - r| < 2^45 := by
  have small : root ≤ 2^30 := by nlinarith
  have le : 5*|x| ≤ root := by
    by_contra! bad
    have h : root+1 ≤ 5*|x| := by omega
    have e := pow_le_pow_left₀ (by omega : 0 ≤ root+1) h 2
    nlinarith [sq_abs x,sq_nonneg x]
  have bound : |x| * s ≤ 322122547 := by
    have aux : 10*(|x| * s) ≤ 2^31+root := by
      nlinarith [mul_le_mul_of_nonneg_right le hs]
    omega
  have product : |x*g*s| ≤ 322122547*98816 := by
    rw [mul_right_comm x g s,abs_mul,abs_mul,abs_of_nonneg hs]
    exact mul_le_mul bound hg (abs_nonneg _) (by norm_num)
  rw [abs_le] at product
  rw [abs_lt]
  omega

/--
id: F0345
from: [I0110, F0058, F0334, F0344]
keywords: [RMSNorm, RoPE, integer rounding, modular wraparound]

One coordinate of the composed equation lifts without wrapping
over the same prime. No modular division by 2^24 is used. -/
theorem lift (a b c s z t : ℤ) (ha : |a| < 2^45) (hb : |b| < 2^45)
    (hc : |c| ≤ 16) (hs : |s| ≤ 16) (hz : |z| ≤ 2^23)
    (ht : -8 ≤ t ∧ t < 8)
    (eq : ((c*a+s*b : ℤ) : ZMod P) = ((2^24*(16*z+t) : ℤ) : ZMod P)) :
    c*a+s*b = 2^24*(16*z+t) := by
  have bound : |c*a+s*b| ≤ 2^52 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    have r := add_le_add (mul_le_mul hc ha.le (abs_nonneg _) (by norm_num))
      (mul_le_mul hs hb.le (abs_nonneg _) (by norm_num))
    exact r.trans (by norm_num)
  exact Parity.no_wrap bound (by rw [abs_le] at hz ⊢; omega) (by decide) eq

/--
id: F0346
from: [I0110, F0333, F0334, F0344]
keywords: [RMSNorm, RoPE, integer rounding, negative inputs]

Correct Euclidean rounding also on negative inputs. -/
theorem decode (a r y h z t : ℤ) (hr : 0 ≤ r ∧ r < 2^24)
    (ht : -8 ≤ t ∧ t < 8)
    (eq : a + 2^23 - r = 2^24*y) (out : h = 16*z+t) (size : |a+2^23-r| < 2^45) :
    y = (a+2^23)/2^24 ∧ |y| < 2^21 ∧ z = (h+8)/16 := by
  rw [abs_lt] at size
  simp only [abs_lt]
  omega

/--
id: F0347
from: [I0073, I0110, F0333]
keywords: [RMSNorm, RoPE, integer rounding, gain divisibility]

The low bits of the first remainder are known before the proof
whenever a power of two divides the public gain times scale. -/
theorem stripGain (x m r y p : ℤ) (hm : p ∣ m) (hd : p ∣ (2:ℤ)^24)
    (eq : x*m + 2^23 - r = 2^24*y) : p ∣ r-2^23 := by
  have e : r-2^23 = x*m-2^24*y := by omega
  rw [e]
  exact dvd_sub (dvd_mul_of_dvd_right hm _) (dvd_mul_of_dvd_left hd _)

/--
id: F0348
from: [I0109, I0110, F0332]
keywords: [RMSNorm, RoPE, integer rounding, input cell count]

The cell count for x can use a public upper bound on its
magnitude. The rotation bound can then be evaluated by the verifier. -/
theorem normWidth (x m cap : ℤ) (hx : |x| ≤ cap) :
    |(x*m+2^23)/2^24| ≤ (cap*|m| + 2^23)/2^24 := by
  have h : |x*m| ≤ cap*|m| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hx (abs_nonneg _)
  rw [abs_le] at h ⊢
  omega

/--
id: F0349
from: [I0109, I0110, F0334, F0348]
keywords: [RMSNorm, RoPE, integer rounding, output magnitude bound]

A per-component bound for the signed output, valid on ties. -/
theorem rotWidth (a b c s A B : ℤ) (ha : |a| ≤ A) (hb : |b| ≤ B) :
    |(c*a+s*b+8)/16| ≤ (|c| * A + |s| * B + 8)/16 := by
  have h : |c*a+s*b| ≤ |c| * A + |s| * B := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left ha (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hb (abs_nonneg _))
  rw [abs_le] at h ⊢
  omega

/--
id: F0350
from: [I0110, F0338, F0342, F0345]
keywords: [RMSNorm, RoPE, integer rounding, composed equations]

Two base-field equations plus a condition on the two centered
low remainders suffice. The right side asserts existence of actual
integer intermediates, not merely an inverse inside the field. -/
theorem joined (f g u z t : Pair) (hf : sq f ≠ 0) (odd : Odd (sq g))
    (div : image f (16,0)) (hc : |(rot f g).1| ≤ 16) (hs : |(rot f g).2| ≤ 16)
    (hu : |u.1| < 2^45) (hv : |u.2| < 2^45)
    (hz : |z.1| ≤ 2^23) (hw : |z.2| ≤ 2^23)
    (ht : -8 ≤ t.1 ∧ t.1 < 8) (hk : -8 ≤ t.2 ∧ t.2 < 8) :
    let out := sm 16 z + t
    let left := rot (rot f g) u
    let right := sm (2^24) out
    (image f t ∧ (left.1 : ZMod P) = (right.1 : ZMod P) ∧
      (left.2 : ZMod P) = (right.2 : ZMod P)) ↔
       ∃ y, u = sm (2^24) y ∧ out = rot (rot f g) y := by
  dsimp only
  rw [← eliminate 24 f g u _ hf odd,low f z t div]
  constructor
  · rintro ⟨mem,h₁,h₂⟩
    refine ⟨Prod.ext ?_ ?_,mem⟩
    · change (((rot f g).1*u.1 - (rot f g).2*u.2 : ℤ) : ZMod P) =
        ((2^24*(16*z.1+t.1) : ℤ) : ZMod P) at h₁
      rw [sub_eq_add_neg,← neg_mul] at h₁
      have w := lift _ _ _ _ _ _ hu hv hc (by simpa using hs : |-(rot f g).2| ≤ 16) hz ht h₁
      simpa only [neg_mul,← sub_eq_add_neg] using w
    · exact lift _ _ _ _ _ _ hu hv hs hc hw hk h₂
  · rintro ⟨eq,mem⟩
    rw [eq]
    exact ⟨mem,rfl,rfl⟩

open Finset

/--
id: F0351
from: [I0110, F0336, F0344]
keywords: [RMSNorm, RoPE, integer rounding, 24-bit projection, scale bound]

The projection is checked as a signed 24-bit value before
normalization. Multiply 5|x| ≤ root by the nonnegative factor 2s−1. -/
theorem scaleCap (x u root s : ℤ) (hu : x^2 ≤ u) (hx : |x| ≤ 2^23)
    (positive : 0 ≤ root) (hi : 32*u + 4295 < (root+1)^2) (hs : 0 ≤ s)
    (limit : 2*root*s ≤ 2^31 + root) :
    |x| * s ≤ 218942668 := by
  have le : 5*|x| ≤ root := by
    by_contra! bad
    have h : root+1 ≤ 5*|x| := by omega
    have e := pow_le_pow_left₀ (by omega : 0 ≤ root+1) h 2
    nlinarith [sq_abs x,sq_nonneg x]
  by_cases h : s = 0
  · simp [h]
  have aux : 10*(|x| * s) ≤ 2^31 + 5*|x| := by
    nlinarith [mul_le_mul_of_nonneg_right le (by omega : 0 ≤ 2*s-1)]
  omega

/--
id: F0352
from: [I0110, F0348, F0351]
keywords: [RMSNorm, RoPE, integer rounding, static gain bound]

A fixed envelope per public gain, independent of this request. -/
theorem staticGain (x g s : ℤ) (hs : 0 ≤ s) (cap : |x| * s ≤ 218942668) :
    |(x*g*s+2^23)/2^24| ≤ (218942668*|g|+2^23)/2^24 := by
  rw [mul_right_comm x g s]
  exact normWidth _ _ _ (by rwa [abs_mul,abs_of_nonneg hs])

/--
id: F0353
from: [I0079, I0110, F0158, F0336]
keywords: [RMSNorm, magnitude bound, sum of squares, input mass]

Bound a 1024-wide pre-projection normalization by a certified
input-gain vector. The output l1 bound works for every permitted row. -/
theorem inputMass (a g : Fin 1024 → ℤ) (root s : ℤ)
    (ha : ∀ i, |a i| ≤ 2^23)
    (hg : ∑ i, g i ^ 2 ≤ 7000^2)
    (pos : 0 ≤ root) (lo : root^2 ≤ 4*(∑ i, a i^2) + 4295)
    (hi : 4*(∑ i, a i^2) + 4295 < (root+1)^2)
    (hs : 0 ≤ s ∧ s ≤ 16519105) (limit : 2*root*s ≤ 2^31 + root) :
    (∑ i, |(a i*g i*s+2^23)/2^24|) ≤ 448512 := by
    have bound : ∑ i, a i^2 ≤ 2^56 := by
      calc
        _ ≤ ∑ _ : Fin 1024, (2^23:ℤ)^2 := sum_le_sum fun i _ => by
          rw [← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) (ha i) _
        _ = _ := by norm_num
    have rootCap : root ≤ 2^30 := by nlinarith
    let mass := ∑ i, |a i| * |g i|
    have c : 2*mass ≤ 7000*(root+1) := by
      have h := sum_mul_sq_le_sq_mul_sq univ (fun i => |a i|) (fun i => |g i|)
      simp only [sq_abs] at h
      have e : mass^2 ≤ (∑ i, a i^2)*7000^2 :=
        h.trans (mul_le_mul_of_nonneg_left hg (sum_nonneg fun _ _ => sq_nonneg _))
      by_contra! bad
      have sq := pow_le_pow_left₀ (by omega : 0 ≤ 7000*(root+1)) bad.le 2
      nlinarith
    have m : s * mass ≤ 7000*2^30 := by
      nlinarith [mul_le_mul_of_nonneg_left c hs.1]
    have total : 2^24 * (∑ i, |(a i*g i*s+2^23)/2^24|) ≤ s*mass+1024*2^23 := by
      have h (i : Fin 1024) : 2^24 * |(a i*g i*s+2^23)/2^24| ≤ s*(|a i| * |g i|)+2^23 := by
        have h0 : s*(|a i| * |g i|) = |a i * g i * s| := by
          rw [abs_mul,abs_mul,abs_of_nonneg hs.1,mul_comm s]
        rw [h0]
        rw [abs_eq_max_neg,abs_eq_max_neg]
        omega
      simpa only [mass,sum_add_distrib,← mul_sum,sum_const,card_univ,Fintype.card_fin,
        nsmul_eq_mul, Nat.cast_ofNat] using sum_le_sum (s := univ) (fun i _ => h i)
    omega

/--
id: F0354
from: [I0110, F0159, F0353]
keywords: [RMSNorm, magnitude bound, 12-bit weights, projection]

Under the input mass cap, a signed 12-bit weight row has a
signed 21-bit projection. The layer gain check is external. -/
theorem projection (x w : Fin 1024 → ℤ) (mass : ∑ i, |x i| ≤ 448512)
    (hw : ∀ i, |w i| ≤ 2048) :
    |((∑ i, w i*x i)+512)/1024| ≤ 897024 := by
  have h : |∑ i, w i*x i| ≤ 2048*448512 := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    apply le_trans _ (mul_le_mul_of_nonneg_left mass (by decide : (0:ℤ) ≤ 2048))
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (hw i) (abs_nonneg _)
  rw [abs_le] at h ⊢
  omega

/--
id: F0355
from: [I0098, I0110, F0335, F0347, F0349, F0352, F0354]
keywords: [RoPE, RMSNorm, layout cost]

Arithmetic for this particular layout, independent of the claim
that the actual model tables meet the stated gain and rotation bounds. -/
theorem stride :
    3*24*128*7 + 25*24*128*8 = (678912:ℕ) ∧
    678912+502696+594320+28*24*128 = (1861944:ℕ) ∧
    1861944*27+59160 = (3*2^24:ℕ) ∧ 3*2^24 < (1861944*28:ℕ) := by
  decide

end Akita.Rotated
