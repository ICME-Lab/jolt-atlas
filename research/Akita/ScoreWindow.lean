import Akita.RadiusLadder
import Akita.EnergyGuard

/-! I0525. A selected dyadic interval certifies both sides of a crossing
without disclosing the two moments. -/
namespace Akita.ScoreWindow
open Finset DiscreteRadius LowEnergy Residue RadiusLadder

abbrev F := ZMod RoundTie.P
def ticket (n r : ℤ) : Prop := 0 ≤ r ∧ r < n
def check (A N e g r : ℤ) : Prop :=
  ((e:F) = (r:F)) ∨ (((e-(A-N):ℤ):F) = (r:F)) ∨ ((g:F) = (r:F))

/--
id: F3530
from: [I0525, F3410, E03692, E03694]
keywords: [energy window, centered filter, virtual range, signed lift]

A free field moment with its downward distance constrained determines
the true energy throughout a nonnegative public window.
-/
theorem energyWindow (h : Row) (U W r : ℤ)
    (cap : ∀ i, |h i| < 2^27) (hu : W-1 ≤ U ∧ U ≤ 2^56)
    (ok : ticket W r) (e : (U:F) - (energy h:F) = (r:F)) :
    U-W+1 ≤ energy h ∧ energy h ≤ U := by
  unfold ticket at ok
  have a := EnergyGuard.lift h (U-r) cap (by omega) (by
    push_cast
    linear_combination -e)
  omega

/--
id: F3531
from: [I0525, F3504, F3506, E03694]
keywords: [mixed moment, discrete radius, Cauchy inequality, energy budget]

A checked tighter budget leaves room to lift a single selected slack.
-/
theorem small (x : Row) (d : ℤ) (hd : 0 < d)
    (budget : d^2*energy (code x d) ≤ 2^114) :
    |dot (code x d) (error x (code x d) d)| ≤ 2^61 := by
  let h := code x d
  let r := error x h d
  have en : 0 ≤ energy h := sum_nonneg fun _ _ => sq_nonneg _
  have sq : dot h r ^ 2 ≤ (2^61)^2 := by
    calc
      _ ≤ energy h*energy r := sum_mul_sq_le_sq_mul_sq univ h r
      _ ≤ energy h*(256*d^2) := mul_le_mul_of_nonneg_left (loss x d hd) en
      _ = 256*(d^2*energy h) := by ring
      _ ≤ 256*2^114 := mul_le_mul_of_nonneg_left budget (by decide)
      _ = (2^61)^2 := by norm_num
  change |dot h r| ≤ _
  rw [abs_le]
  constructor <;> nlinarith only [sq]

/--
id: F3532
from: [I0525, F3500, F3509, E03692]
keywords: [positive divisor, ceiling, strict predecessor, integer threshold]

Dividing a nonpositive score by its positive scale requires a ceiling
on the stabilizer. Negation supplies the strict lower test.
-/
theorem nonpos (t E v : ℤ) (ht : 0 < t) :
    t*v+E ≤ 0 ↔ v+up E t ≤ 0 := by
  have e := Int.emod_add_mul_ediv (E+t-1) t
  have l := Int.emod_nonneg (E+t-1) ht.ne'
  have h := Int.emod_lt_of_pos (E+t-1) ht
  have lo : t*up E t-t < E := by unfold up; omega
  have hi : E ≤ t*up E t := by unfold up; omega
  constructor
  · intro ok
    by_contra bad
    have p := mul_le_mul_of_nonneg_left (by omega : 1 ≤ v+up E t) ht.le
    linarith only [ok,lo,p]
  · intro ok
    have p := mul_le_mul_of_nonneg_left ok ht.le
    linarith only [hi,p]

def upper (d E R S T : ℤ) := d*(S+R^2)-up E d-2*T
def lower (a E R S T J : ℤ) := 2*T-a*(S+R^2)+up E a-1+J
def size (d a E R S J : ℤ) := (d-a)*(S+R^2)+up E a-up E d+J

/--
id: F3533
from: [I0525, F3500, F3503, F3532, E03692]
keywords: [discrete normalization, mixed moment, sparse correction, adjacent score]

The two affine slacks test the exact maximum at d and one corrected
witness at a. Their sum plus one does not depend on the cross moment.
-/
theorem thresholds (x h j : Row) (d a E R : ℤ) (hd : 0 < d) (ha : 0 < a) :
    let S := energy h
    let T := dot h x
    let J := 2*dot j (error x h a)-a*energy j
    let e := upper d E R S T
    let g := lower a E R S T J
    (score x h E R d ≤ 0 ↔ 0 ≤ e) ∧
    (0 < score x (fun i => h i+j i) E R a ↔ 0 ≤ g) ∧
    e+g+1 = size d a E R S J := by
  dsimp only
  have eq (t : ℤ) : score x h E R t = t*(2*dot h x-t*(energy h+R^2))+E := by
    rw [moments x h E R t 0]
    rw [show error x h 0 = x by funext i; simp [error]]
    ring
  refine ⟨?_,?_,by unfold upper lower size; ring⟩
  · rw [eq,nonpos _ _ _ hd]
    unfold upper
    omega
  · rw [improve,eq,show a*(2*dot h x-a*(energy h+R^2))+E+
        a*(2*dot j (error x h a)-a*energy j) =
        a*(2*dot h x-a*(energy h+R^2)+(2*dot j (error x h a)-a*energy j))+E by ring,
        ←not_le, nonpos _ _ _ ha]
    unfold lower
    omega

/--
id: F3534
from: [I0525, F3531, E03694]
keywords: [signed slack, mixed moment, upper bound, public interval]

Two endpoint bounds on the energy window suffice even if the cross
moment is only used modulo the base prime.
-/
theorem bounded (x : Row) (d E R lo hi : ℤ) (hd : 0 < d)
    (window : lo ≤ energy (code x d) ∧ energy (code x d) ≤ hi)
    (budget : d^2*hi ≤ 2^114)
    (l : d*(R^2-lo)-up E d ≤ 2^63) (h : -(2^63) ≤ d*(R^2-hi)-up E d) :
    |upper d E R (energy (code x d)) (dot (code x d) x)| ≤ 3*2^62 := by
  have m := abs_le.mp (small x d hd
    ((mul_le_mul_of_nonneg_left window.2 (sq_nonneg d)).trans budget))
  have eq : dot (code x d) (error x (code x d) d) =
      dot (code x d) x-d*energy (code x d) := by
    simp only [dot,energy,error,mul_sum,←sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [eq] at m
  have a := mul_le_mul_of_nonneg_left window.1 hd.le
  have b := mul_le_mul_of_nonneg_left window.2 hd.le
  unfold upper
  rw [abs_le]
  constructor <;> linarith only [a,b,m,l,h]

/--
id: F3535
from: [I0525, F3533, E03693, E03694]
keywords: [interval cover, ternary choice, virtual range, dyadic slack]

Two low intervals and one reflected interval cover every valid score.
-/
theorem cover (A N e g : ℤ) (_n : 0 < N) (gap : N ≤ A ∧ A ≤ 2*N)
    (width : A ≤ e+g+1 ∧ e+g+1 ≤ A+N) (he : 0 ≤ e) (hg : 0 ≤ g) :
    ∃ r, ticket N r ∧ check A N e g r := by
  by_cases l : e < N
  · exact ⟨e,⟨he,l⟩,Or.inl rfl⟩
  by_cases h : g < N
  · exact ⟨g,⟨hg,h⟩,Or.inr (Or.inr rfl)⟩
  exact ⟨e-(A-N),⟨by omega,by omega⟩,Or.inr (Or.inl rfl)⟩

/--
id: F3536
from: [I0525, F3197, F3534, F3535, E03693, E03694]
keywords: [slack lift, field check, deterministic range, reflected interval]

The chosen range suffices for both signs, even if the prover selects
the least restrictive of the three encodings.
-/
theorem both (A N e g r : ℤ) (gap : N ≤ A ∧ A ≤ 2*N)
    (width : A ≤ e+g+1 ∧ e+g+1 ≤ 2^60)
    (he : |e| ≤ 3*2^62) (ok : ticket N r) (hit : check A N e g r) :
    0 ≤ e ∧ 0 ≤ g := by
  unfold ticket at ok
  have lift (x : ℤ) (b : |x| ≤ 3*2^62+2^60) (eq : (x:F) = (r:F)) : x=r := by
    have t := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _
      (by rw [abs_le]; omega : |r| ≤ 2^60) b
      (by norm_num [RoundTie.P]) (by simpa using eq)
    simpa using t
  rw [abs_le] at he
  rcases hit with h|h|h
  · have := lift _ (by rw [abs_le]; omega) h
    omega
  · have := lift _ (by rw [abs_le]; omega) h
    omega
  · have := lift _ (by rw [abs_le]; omega) h
    omega

/--
id: F3537
from: [I0525, F3502, F3533, F3534, F3536, E03694]
keywords: [discrete radius, normalization, adjacent score, virtual moment, completeness boundary]

With a certified interval for the true energy and a constrained selected
slack, the discrete threshold test holds for the specified predecessor.
-/
theorem crossing (x j : Row) (d a E R lo hi A N r : ℤ)
    (hd : 0 < d) (ha : 0 < a)
    (window : lo ≤ energy (code x d) ∧ energy (code x d) ≤ hi)
    (budget : d^2*hi ≤ 2^114)
    (l : d*(R^2-lo)-up E d ≤ 2^63) (h : -(2^63) ≤ d*(R^2-hi)-up E d)
    (gap : N ≤ A ∧ A ≤ 2*N)
    (width :
      let F0 := size d a E R (energy (code x d))
        (2*dot j (error x (code x d) a)-a*energy j)
      A ≤ F0 ∧ F0 ≤ 2^60)
    (ok : ticket N r)
    (hit : check A N (upper d E R (energy (code x d)) (dot (code x d) x))
      (lower a E R (energy (code x d)) (dot (code x d) x)
        (2*dot j (error x (code x d) a)-a*energy j)) r) :
    test x E R a d := by
  obtain ⟨left,right,eq⟩ := thresholds x (code x d) j d a E R hd ha
  have hs := both A N _ _ r gap (by rw [eq]; exact width)
    (bounded x d E R lo hi hd window budget l h) ok hit
  exact ⟨left.mpr hs.1,_,right.mpr hs.2⟩

end Akita.ScoreWindow
