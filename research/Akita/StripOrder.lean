import Akita.StripPair
import Akita.NearPacket
import Akita.RatioBand

/-! I0697. Public construction and independent integer bounds
for the entire ratio band, without an initial direction test. -/
namespace Akita.StripOrder
open StripPair NearLift NearComparison
open RatioBand (band)
open RatioDirection (cert upper)
open Finset

structure Choice (N D : ℤ) where
  a : ℤ
  b : ℤ
  pos : 0 < b
  left : 720995226*b ≤ a
  right : a ≤ 805224406*b
  fit : 16417*|b*N-a*D|<D
  plan : Plan a b (b*N-a*D)

/--
id: F4957
from: [I0661, I0696, I0697, F4524, F4898, F4922, E04935]
keywords: [reduced representative, rational approximation, strict error, Bezout identity]

Divide out the common factor. The residual cannot increase,
and the resulting pair admits a negative inverse.
-/
theorem reduce (N D M : ℤ) (hd : 0<D) (hm : 0<M) :
    ∃ a b : ℤ, 0 < b ∧ b ≤ M ∧ Int.gcd a b=1 ∧ M*|b*N-a*D|<D := by
  obtain ⟨x,y,hy,cap,err⟩ := NearRatio.approximate N D M hd hm
  let g := (Int.gcd x y : ℤ)
  have hg : 0 < g := by unfold g; exact_mod_cast Int.gcd_pos_of_ne_zero_right x hy.ne'
  obtain ⟨a,ax⟩ : g ∣ x := Int.gcd_dvd_left x y
  obtain ⟨b,byy⟩ : g ∣ y := Int.gcd_dvd_right x y
  have hb := pos_of_mul_pos_right (byy ▸ hy : 0 < g*b) hg.le
  have byb : b ≤ y := by rw [byy]; exact le_mul_of_one_le_left hb.le (by omega)
  refine ⟨a,b,hb,byb.trans cap,?_,?_⟩
  · apply Int.isCoprime_iff_gcd_eq_one.mp
    refine ⟨Int.gcdA x y,Int.gcdB x y,?_⟩
    apply mul_left_cancel₀ hg.ne'
    have h : g=x*Int.gcdA x y+y*Int.gcdB x y := Int.gcd_eq_gcd_ab x y
    linear_combination -h-Int.gcdA x y*ax-Int.gcdB x y*byy
  · have less : M*|y*N-x*D|<D := by
      rw [add_mul,one_mul] at err
      have := abs_nonneg (y*N-x*D)
      by_cases e : |y*N-x*D|=0
      · rwa [e,mul_zero]
      omega
    rw [show y*N-x*D=g*(b*N-a*D) by rw [byy,ax]; ring,abs_mul,abs_of_pos hg] at less
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left
      (le_mul_of_one_le_left (abs_nonneg _) (show 1 ≤ g by omega)) hm.le) less

/--
id: F4958
from: [I0695, I0696, I0697, F4891, F4894, F4952, F4957, E04926, E04935]
keywords: [public plan, original band, uniform denominator order, integer scale]

Any numerator in the half-open scale band has a suitable
plan, determined without inspecting a single coordinate.
-/
theorem available (N D : ℤ) (hd : 0<D) (reg : band N D) : Nonempty (Choice N D) := by
  obtain ⟨a,b,hb,cap,cop,fit⟩ := reduce N D 16417 hd (by decide)
  have err := abs_lt.mp (show |b*N-a*D|<D by have := abs_nonneg (b*N-a*D); omega)
  have l : 720995226*b ≤ a := by
    by_contra! bad
    linarith only [err.2,mul_le_mul_of_nonneg_left reg.1 hb.le,
      mul_le_mul_of_nonneg_right (show a+1 ≤ 720995226*b by omega) hd.le]
  have u : a ≤ 805224406*b := by
    by_contra! bad
    linarith only [err.1,mul_lt_mul_of_pos_left reg.2 hb,
      mul_le_mul_of_nonneg_right (show 805224406*b+1 ≤ a by omega) hd.le]
  obtain ⟨p⟩ := existsPlan a b (b*N-a*D) hb cap l u cop
  exact ⟨⟨a,b,hb,l,u,fit,p⟩⟩

/--
id: F4959
from: [I0659, I0696, I0697, F4510, F4911, F4913, F4955, E04926, E04935]
keywords: [energy before source, preliminary direction box, lifted norm, coordinate cutoff]

First lift the squared norm using the loose address bound. Its
public interval then implies the comparison cap at every position.
-/
theorem energy (x h : Row) (S P : ℤ) (u : totals x h S P)
    (raw : ∀ i, |h i| ≤ 524288) :
    RatioDirection.norm h=S ∧ ∀ i, |h i| ≤ 8208 := by
  obtain ⟨bd,_,_,eq,_⟩ := u
  have nn : 0 ≤ RatioDirection.norm h := sum_nonneg fun _ _ => sq_nonneg _
  have hi := NearProjection.box h 524288 raw
  rw [Fintype.card_fin] at hi
  have sm : RatioDirection.norm h=S := by
    apply CenteredLift.distance _ _ 1 0 (by decide) eq
    rw [abs_le] at bd
    norm_num [m,A,W,abs_of_nonneg nn] at bd hi ⊢
    rw [abs_of_pos (show 0 < S by omega)]
    omega
  refine ⟨sm,fun i => ?_⟩
  have s : (h i)^2 ≤ RatioDirection.norm h :=
    single_le_sum (f:=fun j => (h j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)
  rw [sm] at s
  rw [abs_le] at bd
  norm_num [W,A] at bd
  by_contra! bad
  have t := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 8209)
    (show 8209 ≤ |h i| by omega) 2
  norm_num at t
  omega

/--
id: F4960
from: [I0696, I0697, F4894, F4955, F4959, E04926, E04935]
keywords: [source bound, exact integer strip, signed comparisons, scale window]

A decoded source is small after the energy lift. This uses
only the short strip, before lifting the source or the dot.
-/
theorem source {N D : ℤ} (c : Choice N D) (x h : ℤ) (cap : |h| ≤ 8208)
    (fit : edges c.a (c.b*N-c.a*D) h (c.b*x-c.a*h)) : |x| ≤ J := by
  have l := c.left
  have u := c.right
  have b := c.pos
  unfold edges at fit
  have a : 0 < c.a := by omega
  have hh : |c.a*h| ≤ c.a*8208 := by
    rw [abs_mul,abs_of_pos a]
    exact mul_le_mul_of_nonneg_left cap a.le
  have s : |c.b*x| ≤ c.a*8209 := by
    rw [abs_le] at hh ⊢
    omega
  rw [abs_mul,abs_of_pos b] at s
  apply le_of_mul_le_mul_left _ b
  norm_num [J]
  omega

/--
id: F4961
from: [I0684, I0695, I0696, I0697, F4756, F4760, F4761, F4899, E04926, E04935]
keywords: [honest direction, independent source, upper ratio, canonical band]

For honest rows the tighter input bound follows from the
upper scale alone. The original direction bound is also tighter.
-/
theorem honest (x h : Row) (N D : ℤ) (ok : cert x h 8192 N D) (reg : band N D) :
    (∀ i, |x i| ≤ J) ∧ ∀ i, |h i| ≤ 8208 := by
  have cap := fun z (_ : RatioBox.bounded z 8192) => upper _ _ _ _ _ ok z
  have t := RatioBox.closed x 8192 N D (by decide) ok.1 cap
  rw [ok.2.2.2] at t
  refine ⟨fun i => ?_,fun i => (t i).trans (by decide)⟩
  have q := ok.2.1
  have r := RatioBox.axis x 8192 N D (by decide) cap i
  rw [abs_mul,abs_of_pos q] at r
  apply le_of_mul_le_mul_left _ q
  norm_num [J]
  have := reg.2
  omega

end Akita.StripOrder
