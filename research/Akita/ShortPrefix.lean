import Akita.RadiusLadder

/-! I0543. A bounded integer evaluator for the one-refinement
trajectory. Guard any fixed-width preconditions before use. -/
namespace Akita.ShortPrefix
open Finset Residue LowEnergy DiscreteRadius
def eps : ℤ := 4295*2^46
def B : ℤ := 2^24
def radix : ℤ := 2^48
def combine (h l : ℤ) := radix*h+l

/--
id: F3651
from: [I0543, E03814]
keywords: [two words, signed energy, short limbs, integer square]

Normalize one square by carrying the upper part of the middle
product first. The remaining low component needs one carry.
-/
theorem limb (x h l : ℤ) (eq : x = B*h+l) :
    let m := 2*h*l
    let r := l*l + B*(m%B)
    combine (h*h+m/B+r/radix) (r%radix) = x^2 := by
  dsimp only
  rw [eq]
  have e := Int.emod_add_mul_ediv (2*h*l) B
  have t := Int.emod_add_mul_ediv (l*l+B*(2*h*l%B)) radix
  unfold combine radix B at *
  linear_combination t + 16777216*e

/--
id: F3652
from: [I0543, F3651, E03814]
keywords: [square, cross product, unsigned bounds, two limbs]

The same square supports ordinary coordinates and scaled trial
divisors through 55 input bits.
-/
theorem bounds (x : ℤ) (hx : 0 ≤ x ∧ x < 2^55) :
    let h := x/B
    let l := x%B
    let m := 2*h*l
    let r := l*l + B*(m%B)
    h*h < 2^62 ∧ m < 2^56 ∧ 0 ≤ r ∧ r < 2^49 ∧ h*h+m/B+r/radix < 2^63 := by
  let h := x/B
  let l := x%B
  have hh : 0 ≤ h ∧ h < 2^31 := by unfold h B; omega
  have hl : 0 ≤ l ∧ l < 2^24 := by unfold l B; omega
  have a : h*h < (2:ℤ)^31*2^31 := mul_lt_mul_of_nonneg_of_pos hh.2 hh.2.le hh.1 (by decide)
  have b : l*l < (2:ℤ)^24*2^24 := mul_lt_mul_of_nonneg_of_pos hl.2 hl.2.le hl.1 (by decide)
  have c : h*l < (2:ℤ)^31*2^24 := mul_lt_mul_of_nonneg_of_pos hh.2 hl.2.le hh.1 (by decide)
  have d := mul_nonneg hl.1 hl.1
  change h*h < 2^62 ∧ 2*h*l < 2^56 ∧ 0 ≤ l*l+B*(2*h*l%B) ∧ l*l+B*(2*h*l%B)<2^49 ∧
    h*h+(2*h*l)/B+(l*l+B*(2*h*l%B))/radix < 2^63
  rw [mul_assoc 2]
  unfold radix B
  omega

/--
id: F3653
from: [I0543, E03814]
keywords: [prefix energy, unsigned reduction, headroom, stabilizer]

The stabilized energy of a full signed row fits below 107 bits
and exceeds the left trial even for the smaller direction radius.
-/
theorem total (x : Row) (h : ∀ i, |x i| < 2^48) :
    65536^2*(8192^2+256) < energy x + eps ∧ energy x + eps < 2^107 := by
  have lo : 0 ≤ energy x := sum_nonneg (fun i _ => sq_nonneg _)
  have hi : energy x ≤ 1024*(2^48)^2 := by
    apply le_trans (b := ∑ _ : Fin 1024, ((2:ℤ)^48)^2)
    · exact sum_le_sum fun i _ => by
        simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg (x i)) (h i).le 2
    simp
  unfold eps
  omega

/--
id: F3654
from: [I0543, F3653]
keywords: [scaled divisor, ladder step, normalized input, unsigned square]

When its predecessor has failed the lower bracket, a trial within
twice that predecessor admits the same 55-bit square procedure.
-/
theorem trial (s a d R : ℤ) (ha : 0 < a) (hd : a ≤ d ∧ d ≤ 2*a) (hr : 8192 ≤ R)
    (lo : a^2*(R^2+256)<s) (hi : s < 2^107) :
    d*R < 2^55 ∧ 16*d < 2^55 := by
  have h : a*R < 2^54 := by
    by_contra! z
    have m := pow_le_pow_left₀ (by norm_num : (0:ℤ)≤2^54) z 2
    nlinarith [sq_nonneg a]
  have r := mul_le_mul_of_nonneg_right hd.2 (by omega : 0 ≤ R)
  have e := mul_le_mul_of_nonneg_left (show 16 ≤ R by omega) (ha.le.trans hd.1)
  rw [mul_assoc] at r
  rw [mul_comm d 16] at e
  omega

/--
id: F3655
from: [I0543, F3039, F3504, F3514, E03814]
keywords: [exact rounding, discrete radius, energy test, quotient repair]

A candidate quotient with the signed half-open residual gives
an exact score decision independently of how it was seeded.
-/
theorem scoreTest (x h : Row) (d R : ℤ) (hd : 0 < d)
    (q : ∀ i, -d ≤ 2*(x i-d*h i) ∧ 2*(x i-d*h i) < d) :
    level x eps R d ≤ 0 ↔ energy x+eps ≤ (d*R)^2 + energy (error x h d) := by
  have e : code x d = h := funext fun i => (RadiusCrossing.nearest _ _ _ hd).mpr (q i)
  rw [level,e,score,mul_pow]
  omega

/--
id: F3656
from: [I0543, F3514, F3655]
keywords: [discrete radius, two trials, stabilized norm, exact implementation]

The lower trial and its successor suffice when the upper bracket
and the spacing rule hold.
-/
theorem choose (x h : Row) (a b d R : ℤ)
    (ha : 0 < a) (ab : a < b) (bd : b < d)
    (step : d ≤ 131072*(d-b)) (hr : 8192 ≤ R)
    (lo : a^2*(R^2+256) < energy x+eps) (hi : energy x+eps ≤ b^2*(R^2+256))
    (q : ∀ i, -b ≤ 2*(x i-b*h i) ∧ 2*(x i-b*h i) < b) :
    if energy x+eps ≤ (b*R)^2+energy (error x h b) then test x eps R a b
    else test x eps R b d := by
  have eq := scoreTest x h b R (ha.trans ab) q
  rcases RadiusLadder.choose x eps R a b d ha ab bd step hr lo hi with e|e
  · rw [if_pos (eq.mp e.1)]; exact e.2
  · rw [if_neg (fun ht => (not_le.mpr e.1) (eq.mpr ht))]
    exact e.2

/--
id: F3657
from: [I0543, F3653, E03816]
keywords: [zero row, initial divisor, stabilizer, boundary condition]

A zero input can reach the initial endpoint at ten direction bits.
The eight-bit direction necessarily starts above that endpoint.
-/
theorem endpoint : eps ≤ 65536^2*32768^2 ∧ 65536^2*(8192^2+256) < eps := by
  decide

end Akita.ShortPrefix
